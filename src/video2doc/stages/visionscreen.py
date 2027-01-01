"""visionscreen 阶段：低信息量画面的视觉过筛。

多数画面的价值靠 OCR 文字就能判断（板书/代码字多，空镜/出镜字少）。
但有一类画面文字判断不了：梗图（字少却有趣）vs 纯装饰空镜（字少且无趣）。
本阶段把这些「文字上拿不准」的画面当成图片发给视觉模型裁决：
梗图留下、空镜和真人出镜丢掉。

只有过了「信息密度闸门」的画面才送视觉模型，控制成本；
文字信息量大的画面（板书/代码/图表）直接自动保留，不烧视觉调用。

判定结果按（帧内容哈希 + 模型 + 压缩参数）缓存，帧没变不重复调用。
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ..config import Config, VisionScreenConfig
from ..pipeline import Context, Stage
from ..schema import Alignment, VisualMoment
from ..utils.code import looks_like_code
from ..writing import make_llm

VISION_SYSTEM = """你是视频图文教程的画面审核员。用户会给你一张视频截图，以及该时刻的旁白文字（正在讲的内容）。
请判断这张截图是否值得插入图文教程。

判断的核心问题：这张画面是在「图解旁白正在讲的内容」，还是只是与旁白无关的空镜/装饰？

值得保留（verdict=keep）：
- 画面正在可视化旁白所讲的内容——即使画面本身几乎没有文字，只要图与旁白相互印证（例如旁白在讲"由640台机器组成的超级计算机"，画面正是机房），就保留
- 板书、PPT、图表、代码、软件界面等有信息量的画面
- 画面上叠加了关键词、标题或概念词的画面（即使同时有人出镜）
- 梗图、表情包、趣味画面：即使文字很少，但只要有趣、能增添教程趣味，就保留

不值得保留（verdict=drop）：
- 与旁白内容没有视觉关联的空镜、装饰性画面（画面与正在讲的话对不上号）
- 纯装饰、无信息量、也与旁白无关的画面
- 真人出镜口播镜头，且画面上除了烧录字幕外没有任何标题、关键词、图表或演示内容
  （注意：底部普通字幕只是口播的文字化，不算信息层）

只输出一个 JSON 对象：
{"verdict": "keep" 或 "drop", "reason": "一句话理由", "description": "verdict=keep 时用一句话描述画面内容（供教程图注使用）；verdict=drop 时留空字符串"}"""


class VisionScreenStage(Stage):
    name = "visionscreen"
    title = "视觉过筛"
    version = 2
    requires = ("align",)

    def params(self, config: Config) -> dict:
        return {
            "visionscreen": config.visionscreen.model_dump(),
            "llm": config.llm.model_dump(),
        }

    def run(self, ctx: Context) -> BaseModel:
        alignment = ctx.load("align", Alignment)
        cfg = ctx.config.visionscreen
        moments = alignment.moments

        if not cfg.enabled:
            # 未启用：原样放行，不做任何筛除
            return alignment.model_copy(update={"moments": list(moments)})

        cache = _load_cache(ctx)
        provider = make_llm(ctx.config, cfg.temperature)

        kept: list[VisualMoment] = []
        dropped: list[str] = []
        screened = 0

        for moment in moments:
            if not _needs_vision(moment, cfg):
                kept.append(moment)  # 文字信息量大，自动保留，不烧视觉调用
                continue
            screened += 1
            verdict = _screen_one(ctx, provider, moment, cfg, cache)
            if verdict["keep"]:
                note = verdict.get("description", "")
                if note:
                    moment.vision_note = note
                kept.append(moment)
            else:
                reason = verdict.get("reason", "")
                dropped.append(f"{Path(moment.image).name}（{reason}）" if reason else Path(moment.image).name)

        _save_cache(ctx, cache)

        if dropped:
            preview = "；".join(dropped[:6]) + ("…" if len(dropped) > 6 else "")
            ctx.detail(f"视觉过筛丢弃 {len(dropped)} 张：{preview}")
        ctx.detail(f"送视觉模型 {screened} 张，最终保留 {len(kept)} 张")

        return alignment.model_copy(update={"moments": kept})

    def summary(self, result: BaseModel) -> str:
        assert isinstance(result, Alignment)
        return f"{len(result.moments)} 张画面过筛完毕"


# ------------------------------------------------------------------ 闸门


def _needs_vision(moment: VisualMoment, cfg: VisionScreenConfig) -> bool:
    """判断这张画面是否「文字上拿不准」、需要视觉模型裁决。"""
    ocr = moment.ocr_text.strip()
    if looks_like_code(ocr):
        return False  # 代码画面必留，不浪费视觉调用
    norm = _normalize(ocr)
    if len(norm) < cfg.min_ocr_chars:
        return True  # 字太少，拿不准
    spoken = _normalize(moment.spoken_text)
    if spoken and _overlap(norm, spoken) >= cfg.subtitle_overlap:
        return True  # 文字基本是口播字幕的复读，没有独特信息
    return False  # 字多且独特，自动保留


def _normalize(text: str) -> str:
    """只保留中英文与数字，去掉标点空格，用于重合度比较。"""
    return "".join(ch for ch in text.lower() if ch.isalnum() or "\u4e00" <= ch <= "\u9fff")


def _overlap(a: str, b: str) -> float:
    """a 的 4-gram 中出现在 b 里的比例。"""
    if not a or not b:
        return 0.0
    if len(a) < 4:
        return 1.0 if a in b else 0.0
    grams = [a[i : i + 4] for i in range(len(a) - 3)]
    hits = sum(1 for g in grams if g in b)
    return hits / len(grams)


# ------------------------------------------------------------------ 视觉调用


def _screen_one(
    ctx: Context,
    provider: Any,
    moment: VisualMoment,
    cfg: VisionScreenConfig,
    cache: dict[str, Any],
) -> dict[str, Any]:
    img_path = ctx.job_dir / moment.image
    try:
        content_hash = _file_hash(img_path)
    except OSError:
        return {"keep": True, "reason": "帧文件读不到，默认保留", "description": ""}

    # 缓存键含提示词指纹：提示词一变，旧判定自动作废，不会吃陈粮
    prompt_fp = hashlib.sha256(VISION_SYSTEM.encode("utf-8")).hexdigest()[:8]
    cache_key = f"{prompt_fp}|{content_hash}|{ctx.config.llm.model}|{cfg.max_width}|{cfg.jpeg_quality}"
    if cache_key in cache:
        return cache[cache_key]

    data_uri = _compress_image(img_path, cfg.max_width, cfg.jpeg_quality)
    if data_uri is None:
        return {"keep": True, "reason": "图片压缩失败，默认保留", "description": ""}

    spoken = moment.spoken_text.strip() or "（无）"
    user = f"【该时刻旁白】{spoken}\n【截图】"
    try:
        result = provider.complete_json(VISION_SYSTEM, user, images=[data_uri])
        verdict = str(result.get("verdict", "keep")).strip().lower()
        out = {
            "keep": verdict != "drop",
            "reason": str(result.get("reason", ""))[:120],
            "description": str(result.get("description", ""))[:150],
        }
    except Exception as exc:  # 视觉模型挂了：宁可多留一张，不可误杀
        ctx.detail(f"视觉过筛调用失败（{type(exc).__name__}），默认保留 {moment.image}")
        out = {"keep": True, "reason": f"调用失败：{exc}", "description": ""}

    cache[cache_key] = out
    return out


def _compress_image(path: Path, max_width: int, quality: int) -> str | None:
    """缩放到 max_width 以内并存为 JPEG data URI。"""
    try:
        from PIL import Image

        with Image.open(path) as im:
            im = im.convert("RGB")
            if im.width > max_width:
                ratio = max_width / im.width
                im = im.resize((max_width, max(1, round(im.height * ratio))), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=quality)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


# ------------------------------------------------------------------ 帧级缓存


def _cache_path(ctx: Context) -> Path:
    return ctx.job_dir / "cache" / "vision_screen.json"


def _load_cache(ctx: Context) -> dict[str, Any]:
    path = _cache_path(ctx)
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
    return {}


def _save_cache(ctx: Context, cache: dict[str, Any]) -> None:
    path = _cache_path(ctx)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")