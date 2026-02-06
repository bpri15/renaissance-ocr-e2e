from __future__ import annotations

from typing import Optional

from pydantic import BaseModel


class SaveRequest(BaseModel):
    image_id: str
    raw_text: str
    normalized_text: str
    final_text: str
    corrected_text: str
    timestamp: Optional[str] = None


class SaveResponse(BaseModel):
    image_id: str
    saved_path: str
