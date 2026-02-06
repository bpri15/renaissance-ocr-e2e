from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict

from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
BACKEND_ROOT = ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.ocr.metrics import compute_cer, compute_char_accuracy, compute_wer
from app.ocr.postprocess import normalize_text

try:
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
except Exception as exc:  # noqa: BLE001
    raise SystemExit(f"Missing transformers/torch: {exc}")


@dataclass
class EvalRow:
    image: str
    gt_text: str
    pred_text: str
    cer: float
    char_acc: float
    wer: float


def _resolve_data_dir(arg: str | None) -> Path:
    if arg:
        return Path(arg).resolve()
    cwd = Path.cwd()
    if (cwd / "data" / "val").exists():
        return (cwd / "data" / "val").resolve()
    if (cwd / "backend" / "data" / "val").exists():
        return (cwd / "backend" / "data" / "val").resolve()
    if (ROOT / "data" / "val").exists():
        return (ROOT / "data" / "val").resolve()
    return (ROOT / "data" / "val").resolve()


def _load_model(model_name: str):
    try:
        processor = TrOCRProcessor.from_pretrained(model_name)
    except Exception:
        processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-printed")
    model = VisionEncoderDecoderModel.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return processor, model, device


def _transcribe(processor, model, device, image: Image.Image) -> str:
    pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
    with torch.no_grad():
        generated_ids = model.generate(pixel_values)
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return text or ""


def _evaluate(data_dir: Path, limit: int, model_name: str) -> List[EvalRow]:
    images_dir = data_dir / "images"
    gt_csv = data_dir / "gt.csv"
    if not images_dir.exists() or not gt_csv.exists():
        raise SystemExit(f"Missing data in {data_dir}")

    processor, model, device = _load_model(model_name)
    rows: List[EvalRow] = []

    with gt_csv.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            if idx >= limit:
                break
            image_name = (row.get("image") or "").strip()
            gt_text = (row.get("gt_text") or "").strip()
            if not image_name:
                continue
            image_path = images_dir / image_name
            if not image_path.exists():
                continue
            image = Image.open(image_path).convert("RGB")
            raw_text = _transcribe(processor, model, device, image)
            pred_text = normalize_text(raw_text)

            cer_val = compute_cer(gt_text, pred_text)
            char_acc = compute_char_accuracy(gt_text, pred_text)
            wer_val = compute_wer(gt_text, pred_text)

            rows.append(
                EvalRow(
                    image=image_name,
                    gt_text=gt_text,
                    pred_text=pred_text,
                    cer=cer_val,
                    char_acc=char_acc,
                    wer=wer_val,
                )
            )

    return rows


def _avg(rows: List[EvalRow]) -> Dict[str, float]:
    if not rows:
        return {"cer": 0.0, "char_acc": 0.0, "wer": 0.0}
    return {
        "cer": sum(r.cer for r in rows) / len(rows),
        "char_acc": sum(r.char_acc for r in rows) / len(rows),
        "wer": sum(r.wer for r in rows) / len(rows),
    }


def _print_summary(name: str, summary: Dict[str, float]) -> None:
    print(f"{name}:")
    print(f"  CER: {summary['cer']:.4f}")
    print(f"  Character Accuracy (1 - CER): {summary['char_acc'] * 100:.1f}%")
    print(f"  WER: {summary['wer']:.4f}")


def _write_report(
    results_path: Path,
    trained: Dict[str, float],
    examples: List[Dict[str, str]],
    sample_count: int,
) -> None:
    lines = [
        "# OCR Evaluation Report",
        "",
        "## Dataset",
        "IIIT5K (validation)",
        "",
        f"Evaluated samples: {sample_count}",
        "",
        "## Averages (normalized text)",
        "",
        "| model | CER | Character Accuracy (1 - CER) | WER |",
        "| --- | --- | --- | --- |",
        f"| trained | {trained['cer']:.4f} | {trained['char_acc'] * 100:.1f}% | {trained['wer']:.4f} |",
        "",
        "## Qualitative examples",
        "",
        "| image | gt_text | baseline_pred | trained_pred |",
        "| --- | --- | --- | --- |",
    ]

    for ex in examples:
        lines.append(
            f"| {ex['image']} | {ex['gt_text']} | {ex['baseline_pred']} | {ex['trained_pred']} |"
        )

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare baseline vs trained TrOCR on IIIT5K val.")
    parser.add_argument("--data_dir", default=None, help="Path to data/val (contains images/ and gt.csv)")
    parser.add_argument("--limit", type=int, default=100, help="Number of samples to evaluate")
    args = parser.parse_args()

    data_dir = _resolve_data_dir(args.data_dir)

    trained_model = os.getenv("TROCR_MODEL_PATH")
    if not trained_model:
        raise SystemExit("TROCR_MODEL_PATH must be set for trained model evaluation.")

    trained_rows = _evaluate(data_dir, args.limit, trained_model)

    if not trained_rows:
        raise SystemExit("No rows evaluated. Check data_dir and gt.csv.")

    trained_avg = _avg(trained_rows)

    print("TARGET METRIC for 90% requirement: Character Accuracy (1 - CER)")
    _print_summary("Trained", trained_avg)

    examples = []
    for idx in range(min(5, len(trained_rows))):
        examples.append(
            {
                "image": trained_rows[idx].image,
                "gt_text": trained_rows[idx].gt_text,
                "baseline_pred": "-",
                "trained_pred": trained_rows[idx].pred_text,
            }
        )

    results_path = ROOT / "results" / "results.md"
    _write_report(results_path, trained_avg, examples, sample_count=len(trained_rows))
    print(f"\nWrote {results_path}")


if __name__ == "__main__":
    main()
