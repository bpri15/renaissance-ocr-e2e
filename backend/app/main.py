from __future__ import annotations

import io
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image

from app.ocr.trocr import transcribe
from app.ocr.postprocess import normalize_text, postprocess_pipeline
import csv

from app.ocr.metrics import compute_cer, compute_char_accuracy, summarize_metrics
from app.storage.files import save_correction, load_correction, ensure_output_dir
from app.schemas import SaveRequest, SaveResponse

app = FastAPI(title="Renaissance OCR E2E")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/ocr")
async def ocr_image(file: UploadFile = File(...), use_llm: bool = False) -> Dict[str, Any]:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="file must be an image")

    content = await file.read()
    try:
        image = Image.open(io.BytesIO(content)).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"invalid image: {exc}")

    raw_text = transcribe(image)
    normalized_text = normalize_text(raw_text)
    final_text = postprocess_pipeline(raw_text, use_llm=use_llm)

    return {
        "raw_text": raw_text,
        "normalized_text": normalized_text,
        "final_text": final_text,
    }


@app.post("/save", response_model=SaveResponse)
def save_correction_endpoint(payload: SaveRequest) -> SaveResponse:
    ensure_output_dir()
    data = payload.dict()
    if not data.get("timestamp"):
        data["timestamp"] = datetime.utcnow().isoformat() + "Z"
    saved_path = save_correction(payload.image_id, data)
    return SaveResponse(image_id=payload.image_id, saved_path=str(saved_path))


@app.get("/download/{image_id}")
def download_correction(image_id: str) -> JSONResponse:
    data = load_correction(image_id)
    if data is None:
        raise HTTPException(status_code=404, detail="not found")
    return JSONResponse(content=data)


@app.post("/eval")
def eval_samples() -> Dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    samples_dir = root / "data" / "samples"
    images_dir = samples_dir / "images"
    gt_csv = samples_dir / "gt.csv"

    if not images_dir.exists() or not gt_csv.exists():
        raise HTTPException(status_code=400, detail="sample data not found")

    rows = []
    with gt_csv.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image_name = (row.get("image") or "").strip()
            gt_text = (row.get("gt_text") or "").strip()
            if not image_name:
                continue
            image_path = images_dir / image_name
            if not image_path.exists():
                continue
            image = Image.open(image_path).convert("RGB")
            raw_text = transcribe(image)
            normalized_text = normalize_text(raw_text)

            cer_raw = compute_cer(gt_text, raw_text)
            cer_norm = compute_cer(gt_text, normalized_text)
            char_acc_raw = compute_char_accuracy(gt_text, raw_text)
            char_acc_norm = compute_char_accuracy(gt_text, normalized_text)

            rows.append(
                {
                    "image": image_name,
                    "gt_text": gt_text,
                    "raw_text": raw_text,
                    "normalized_text": normalized_text,
                    "cer_raw": round(cer_raw, 4),
                    "cer_norm": round(cer_norm, 4),
                    "char_acc_raw": round(char_acc_raw, 4),
                    "char_acc_norm": round(char_acc_norm, 4),
                }
            )

    summary = summarize_metrics(rows)
    return {"count": len(rows), "rows": rows, "summary": summary}
