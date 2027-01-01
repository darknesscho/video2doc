"""Apple Vision OCR。macOS 系统自带，走神经引擎，零模型下载。

仅 macOS 可用；其他平台 requires_module 探测显示缺少，
auto 仍走 rapidocr，不会炸。
"""

from __future__ import annotations

from pathlib import Path

from ...errors import ToolMissingError
from ...schema import TextBlock
from .base import OCRProvider, register

# config.language → Vision 语言标签
_LANGUAGES = {
    "ch": ["zh-Hans", "zh-Hant", "en"],
    "zh": ["zh-Hans", "zh-Hant", "en"],
    "en": ["en"],
}


@register
class AppleVisionProvider(OCRProvider):
    name = "apple-vision"
    label = "Apple Vision（系统自带，神经引擎）"
    requires_module = "Vision"
    # 每次调用独立 request + handler 实例，可安全并行
    parallel_safe = True

    def __init__(self, config) -> None:  # noqa: ANN001 - 与基类保持一致
        super().__init__(config)
        self._languages = list(_LANGUAGES.get(config.language, [config.language, "en"]))

    def warmup(self) -> None:
        # 先在主线程丢弃一个 request，让系统预载识别模型
        self._make_request()

    def _make_request(self):
        try:
            import Vision
        except ImportError as exc:
            raise ToolMissingError(
                "Apple Vision 不可用",
                hint="此引擎仅 macOS：pip install pyobjc-framework-Vision，或把 ocr.provider 改回 rapidocr。",
            ) from exc
        request = Vision.VNRecognizeTextRequest.alloc().init()
        # 新版 SDK 下 pyobjc 把这些属性映射成只读，必须走显式 setter；
        # Accurate(=0) 本来就是默认值，显式写上只为言明意图
        request.setRecognitionLevel_(getattr(Vision, "VNRequestTextRecognitionLevelAccurate", 0))
        request.setRecognitionLanguages_(self._languages)
        request.setUsesLanguageCorrection_(True)
        return request

    def read(self, image: Path) -> list[TextBlock]:
        import Vision
        from Foundation import NSURL

        url = NSURL.fileURLWithPath_(str(image))
        handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(url, None)
        request = self._make_request()
        result = handler.performRequests_error_([request], None)
        ok = result[0] if isinstance(result, tuple) else result
        if not ok:
            # 单帧权限/格式问题不该炸掉整个阶段，按没读到算
            return []

        # pyobjc 把 results 映射成 bound_selector，得调用它
        results = request.results
        observations = (results() if callable(results) else results) or []
        size = _image_size(image)
        rows = []
        for obs in observations:
            candidates = obs.topCandidates_(1)
            if candidates is None or len(candidates) == 0:
                continue
            text = candidates[0].string().strip()
            if not text:
                continue
            box = obs.boundingBox()
            # Vision 坐标原点在左下；排序用垂直中心，中心相近按 x 排
            center_y = box.origin.y + box.size.height / 2
            rows.append((-center_y, box.origin.x, float(candidates[0].confidence()), text, box))

        rows.sort(key=lambda r: (r[0], r[1]))
        return [
            TextBlock(
                text=text,
                confidence=round(conf, 4),
                box=_pixel_box(box, size),
            )
            for _, _, conf, text, box in rows
        ]


def _image_size(image: Path) -> tuple[float, float] | None:
    try:
        from PIL import Image

        with Image.open(image) as img:
            return float(img.width), float(img.height)
    except OSError:
        return None


def _pixel_box(box, size: tuple[float, float] | None) -> list[float]:
    """Vision 归一化坐标（原点左下）→ 像素坐标（原点左上），与 RapidOCR 约定一致。"""
    if not size:
        return [0.0, 0.0, 0.0, 0.0]
    width, height = size
    x0 = box.origin.x * width
    x1 = (box.origin.x + box.size.width) * width
    y0 = (1.0 - box.origin.y - box.size.height) * height
    y1 = (1.0 - box.origin.y) * height
    return [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)]