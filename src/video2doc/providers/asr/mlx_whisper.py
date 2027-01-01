"""本地 mlx-whisper。Apple Silicon 专用，Mac 上的默认方案。

与 faster-whisper 的差异（0.4.x 实测）：
- 没有 batched pipeline，单路跑整机音频；
- 没有独立 VAD 参数，整段 wav 直接递进去；
- 没有原生 hotwords，热词只靠 initial_prompt 生效；
- segment 自带 start/end/avg_logprob，映射规则与 faster-whisper 一致。
"""

from __future__ import annotations

import math
from pathlib import Path

from ...errors import StageError, ToolMissingError
from ...hotwords import build_initial_prompt
from ...schema import Utterance
from ...utils.common import hms
from .base import ASRProvider, ProgressFn, register


@register
class MLXWhisperProvider(ASRProvider):
    name = "mlx-whisper"
    label = "本地 mlx-whisper（Apple Silicon）"
    requires_module = "mlx_whisper"

    def transcribe(
        self,
        audio: Path,
        *,
        language: str,
        hotwords: list[str],
        initial_prompt: str | None = None,
        progress: ProgressFn | None = None,
    ) -> list[Utterance]:
        try:
            import mlx_whisper
        except ImportError as exc:
            raise ToolMissingError(
                "未安装 mlx-whisper",
                hint='uv pip install mlx-whisper（仅 Apple Silicon）；或把 asr.provider 改成 faster-whisper / openai。',
            ) from exc

        model = _resolve_model(self.config.model)
        prompt = build_initial_prompt(hotwords, language, initial_prompt)
        if progress:
            progress(f"识别中… {model}（首次运行会下载模型）")

        try:
            result = mlx_whisper.transcribe(
                str(audio),
                path_or_hf_repo=model,
                language=language or None,
                initial_prompt=prompt,
                # 长视频里减少复读机现象，与 faster-whisper provider 同策略
                condition_on_previous_text=False,
                word_timestamps=False,
            )
        except StageError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise StageError(
                f"mlx-whisper 识别失败：{model}",
                hint=_model_hint(str(exc)),
            ) from exc

        utterances: list[Utterance] = []
        for segment in result.get("segments") or []:
            text = (segment.get("text") or "").strip()
            if not text:
                continue
            utterances.append(
                Utterance(
                    start=round(float(segment.get("start", 0.0)), 3),
                    end=round(float(segment.get("end", 0.0)), 3),
                    text=text,
                    confidence=_confidence(segment.get("avg_logprob")),
                )
            )
        if progress and utterances:
            progress(f"识别完成：{len(utterances)} 句 / {hms(utterances[-1].end)}")
        return utterances


def _resolve_model(model: str) -> str:
    """本地目录或 HF/ModelScope 仓库名都收；默认值 large-v3 不是合法 mlx 仓库，直接拦下。"""
    if not model or model == "large-v3":
        raise StageError(
            "mlx-whisper 需要显式指定模型",
            hint='asr.model 填本地模型目录或仓库名，如 "mlx-community/whisper-large-v3-turbo"。',
        )
    return model


def _confidence(avg_logprob: float | None) -> float | None:
    if avg_logprob is None:
        return None
    try:
        return round(min(1.0, max(0.0, math.exp(avg_logprob))), 3)
    except (ValueError, OverflowError):
        return None


def _model_hint(message: str) -> str:
    lowered = message.lower()
    if any(key in lowered for key in ("download", "connect", "resolve", "401", "403", "timeout", "xet")):
        return (
            "模型下载失败。依次尝试：\n"
            '  1) 国内镜像：export HF_ENDPOINT="https://hf-mirror.com"\n'
            "  2) 从 ModelScope 下到本地目录，再把 asr.model 指向该目录\n"
            '  3) 改用云端：asr.provider = "openai"'
        )
    return f"检查模型名或本地目录是否存在。\n原始错误：{message[:300]}"