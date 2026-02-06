# Backend

FastAPI service for OCR using TrOCR, text post-processing, and evaluation metrics.

## Prerequisites
- Python 3.10+
- pip

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## API
- `GET /health`
- `POST /ocr` (multipart form file `file`)
- `POST /save` (JSON: `image_id`, `raw_text`, `normalized_text`, `final_text`, `corrected_text`, `timestamp?`)
- `GET /download/{image_id}`
- `POST /eval`

## Notes
- TrOCR model: `microsoft/trocr-base-printed`
- Output JSON files are stored in `app/storage/output/`
