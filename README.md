# Renaissance OCR E2E — Full Project Report

## Overview
Renaissance OCR E2E is an end-to-end OCR annotation MVP that combines a transformer OCR backend with a modern annotation UI and evaluation tooling. It supports:
- OCR inference using TrOCR (Hugging Face transformers)
- Post-processing (normalization + optional LLM hook)
- Human-in-the-loop correction with save/download
- Evaluation metrics (CER, Character Accuracy, WER)
- Tiny fine-tuning workflow and comparative reporting

## Tech stack
**Backend**
- Python 3.9+
- FastAPI
- Transformers (Hugging Face)
- PyTorch
- PIL/Pillow
- jiwer (CER/WER)
- accelerate (Trainer support)

**Frontend**
- Next.js (App Router)
- React + TypeScript
- Fetch API
- Plain CSS

## Architecture
```
+----------------------+          HTTP           +---------------------------+
| Next.js Frontend     | <---------------------> | FastAPI Backend           |
| Upload + Annotate    |                         | TrOCR + Postprocess       |
+----------------------+                         +-------------+-------------+
                                                        |
                                                        v
                                           +---------------------------+
                                           | JSON Storage (outputs)    |
                                           +---------------------------+
```

## Monorepo structure
```
/
  backend/
    app/
      main.py
      ocr/
        trocr.py
        postprocess.py
        metrics.py
        run_eval.py
        train_trocr_small.py
        make_report.py
      storage/
        files.py
      schemas.py
    requirements.txt
    README.md
  frontend/
    app/
      page.tsx
      api/health/route.ts
      globals.css
    components/
      Uploader.tsx
      TextEditor.tsx
      ResultsPanel.tsx
      Toast.tsx
    lib/
      api.ts
  data/
    train/
    val/
    samples/
  results/
    results.md
  README.md
```

## Quickstart
**Backend**
```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

**Frontend**
```bash
cd frontend
npm install
npm run dev
```

**Env vars**
```bash
export NEXT_PUBLIC_BACKEND_URL=http://localhost:8000
export TROCR_MODEL_PATH=/absolute/path/to/checkpoint
```

## Backend API
Base URL: `http://localhost:8000`

- `GET /health`
  - Response: `{ "status": "ok" }`

- `POST /ocr?use_llm=false`
  - Input: multipart form `file`
  - Output:
    ```json
    {
      "raw_text": "...",
      "normalized_text": "...",
      "final_text": "..."
    }
    ```

- `POST /save`
  - Input:
    ```json
    {
      "image_id": "img-...",
      "raw_text": "...",
      "normalized_text": "...",
      "final_text": "...",
      "corrected_text": "...",
      "timestamp": "2026-02-06T12:34:56Z"
    }
    ```
  - Output:
    ```json
    { "image_id": "img-...", "saved_path": "/.../backend/app/storage/output/img-....json" }
    ```

- `GET /download/{image_id}`
  - Output: saved JSON payload or 404

- `POST /eval`
  - Uses `data/samples` and returns per-sample rows + summary

## Frontend UI
- Left panel: image upload + preview + Run OCR
- Right panel: tabs for Raw OCR / Normalized OCR / Corrected Text
- Buttons:
  - Run OCR
  - Use Normalized as starting text
  - Save correction
  - Download JSON
- Backend health indicator + backend URL display

## Post-processing and LLM hook
- `normalize_text` performs light cleanup:
  - whitespace normalization
  - ligature fix (`ſ` → `s`)
  - repeated punctuation reduction
  - conservative OCR confusion fixes
- `postprocess_pipeline` optionally calls `llm_correct_text` when `use_llm=true`.
- `llm_correct_text` is a stub ready for OpenAI/Gemini integration.

## Evaluation
**Metrics**
- CER (Character Error Rate)
- Character Accuracy = 1 - CER
- WER (Word Error Rate)

**Target metric requirement**
- Character Accuracy (1 - CER) ≥ **90%**

### Run evaluation (val set)
```bash
python3 backend/app/ocr/run_eval.py --data_dir data/val --limit 100
```

### Run tiny fine-tuning
```bash
python3 backend/app/ocr/train_trocr_small.py
```

### Generate mentor-grade report (trained only)
```bash
export TROCR_MODEL_PATH=/absolute/path/to/checkpoint
PYTHONPATH=backend python3 -m app.ocr.make_report --data_dir data/val --limit 100
```

## Demo workflow
1) Upload an image (preview appears)
2) Run OCR
3) Inspect raw and normalized output
4) Edit corrected text
5) Save correction (JSON stored in backend)
6) Download JSON

## Troubleshooting
- **Model download**: first run will fetch model weights from Hugging Face.
- **CPU vs GPU**: CUDA used if available; CPU is slower.
- **CORS**: backend allows `http://localhost:3000`. Update `allow_origins` in `backend/app/main.py` if needed.
- **Trainer errors**: ensure `accelerate>=0.26` is installed.

## Test Results
See `results/results.md` for the latest metrics, qualitative examples, and report outputs.
