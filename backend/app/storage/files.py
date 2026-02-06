from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def ensure_output_dir() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR


def _path_for(image_id: str) -> Path:
    safe_id = image_id.strip().replace("/", "_")
    return OUTPUT_DIR / f"{safe_id}.json"


def save_correction(image_id: str, payload: Dict[str, Any]) -> Path:
    ensure_output_dir()
    path = _path_for(image_id)
    path.write_text(json.dumps(payload, indent=2))
    return path


def load_correction(image_id: str) -> Optional[Dict[str, Any]]:
    path = _path_for(image_id)
    if not path.exists():
        return None
    return json.loads(path.read_text())
