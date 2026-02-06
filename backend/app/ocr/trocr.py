from __future__ import annotations

import os
from typing import Optional, Tuple

from PIL import Image

try:
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
except Exception:  # noqa: BLE001
    torch = None
    TrOCRProcessor = None
    VisionEncoderDecoderModel = None


_DEFAULT_MODEL = "microsoft/trocr-base-printed"
_model_name = os.getenv("TROCR_MODEL_NAME", _DEFAULT_MODEL)
_processor: Optional[TrOCRProcessor] = None
_model: Optional[VisionEncoderDecoderModel] = None
_device: Optional[str] = None


def _load_model() -> Tuple[TrOCRProcessor, VisionEncoderDecoderModel, str]:
    global _processor, _model, _device
    if _processor is not None and _model is not None and _device is not None:
        return _processor, _model, _device
    if TrOCRProcessor is None or VisionEncoderDecoderModel is None or torch is None:
        raise RuntimeError("transformers/torch not available")

    _processor = TrOCRProcessor.from_pretrained(_model_name)
    _model = VisionEncoderDecoderModel.from_pretrained(_model_name)
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    _model.to(_device)
    _model.eval()
    return _processor, _model, _device


def transcribe(image: Image.Image) -> str:
    """Run TrOCR on a PIL image and return raw text."""
    processor, model, device = _load_model()
    pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
    with torch.no_grad():
        generated_ids = model.generate(pixel_values)
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return text or ""
