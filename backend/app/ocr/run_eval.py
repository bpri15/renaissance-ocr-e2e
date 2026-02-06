from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
BACKEND_ROOT = ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.ocr.metrics import compute_cer, compute_char_accuracy, compute_wer
from app.ocr.postprocess import normalize_text
from app.ocr.trocr import transcribe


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


def _print_table(rows: list[dict]) -> None:
    if not rows:
        print("No samples found.")
        return

    headers = [
        "image",
        "cer_raw",
        "cer_norm",
        "char_acc_raw_pct",
        "char_acc_norm_pct",
        "wer_raw",
        "wer_norm",
    ]
    widths = {h: max(len(h), max(len(str(r[h])) for r in rows)) for h in headers}

    line = " | ".join(h.ljust(widths[h]) for h in headers)
    sep = "-+-".join("-" * widths[h] for h in headers)
    print(line)
    print(sep)
    for row in rows:
        print(" | ".join(str(row[h]).ljust(widths[h]) for h in headers))


def _write_markdown(results_path: Path, summary: dict, examples: list[dict], sample_count: int) -> None:
    results_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# OCR Evaluation Results",
        "",
        "## Dataset",
        "IIIT5K",
        "",
        f"Evaluated samples: {sample_count}",
        "",
        "## Summary",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| cer_raw | {summary['cer_raw']} |",
        f"| cer_norm | {summary['cer_norm']} |",
        f"| char_acc_raw_pct | {summary['char_acc_raw_pct']}% |",
        f"| char_acc_norm_pct | {summary['char_acc_norm_pct']}% |",
        f"| wer_raw | {summary['wer_raw']} |",
        f"| wer_norm | {summary['wer_norm']} |",
        "",
        f"Character Accuracy (1 - CER): {summary['char_acc_norm_pct']}%",
        "",
        "## Qualitative examples",
        "",
        "| image | gt_text | pred_text |",
        "| --- | --- | --- |",
    ]
    for ex in examples:
        lines.append(f"| {ex['image']} | {ex['gt_text']} | {ex['pred_text']} |")

    results_path.write_text("\n".join(lines) + "\n")


def run() -> None:
    parser = argparse.ArgumentParser(description="Run OCR evaluation on IIIT5K val set.")
    parser.add_argument("--data_dir", default=None, help="Path to data/val (contains images/ and gt.csv)")
    parser.add_argument("--limit", type=int, default=100, help="Number of samples to evaluate")
    parser.add_argument(
        "--use_trained",
        action="store_true",
        help="Load model from TROCR_MODEL_PATH instead of base model",
    )
    args = parser.parse_args()

    data_dir = _resolve_data_dir(args.data_dir)
    images_dir = data_dir / "images"
    gt_csv = data_dir / "gt.csv"

    if not images_dir.exists() or not gt_csv.exists():
        print(f"Sample data not found at {data_dir}")
        return

    if args.use_trained:
        model_path = os.getenv("TROCR_MODEL_PATH")
        if not model_path:
            raise SystemExit("TROCR_MODEL_PATH must be set when --use_trained is used.")
        os.environ["TROCR_MODEL_NAME"] = model_path

    rows: list[dict] = []
    with gt_csv.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            if idx >= args.limit:
                break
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
            wer_raw = compute_wer(gt_text, raw_text)
            wer_norm = compute_wer(gt_text, normalized_text)

            rows.append(
                {
                    "image": image_name,
                    "gt_text": gt_text,
                    "raw_text": raw_text,
                    "normalized_text": normalized_text,
                    "cer_raw": round(cer_raw, 4),
                    "cer_norm": round(cer_norm, 4),
                    "char_acc_raw_pct": round(char_acc_raw * 100, 1),
                    "char_acc_norm_pct": round(char_acc_norm * 100, 1),
                    "wer_raw": round(wer_raw, 4),
                    "wer_norm": round(wer_norm, 4),
                }
            )

    if not rows:
        print("No valid samples found.")
        return

    def _avg(key: str) -> float:
        return sum(float(r[key]) for r in rows) / len(rows)

    summary = {
        "cer_raw": round(_avg("cer_raw"), 4),
        "cer_norm": round(_avg("cer_norm"), 4),
        "char_acc_raw_pct": round(_avg("char_acc_raw_pct"), 1),
        "char_acc_norm_pct": round(_avg("char_acc_norm_pct"), 1),
        "wer_raw": round(_avg("wer_raw"), 4),
        "wer_norm": round(_avg("wer_norm"), 4),
    }

    print("TARGET METRIC for 90% requirement: Character Accuracy (1 - CER)")
    _print_table(rows[:10])
    print("\nAverages")
    print(f"AVG CER (raw/norm): {summary['cer_raw']} / {summary['cer_norm']}")
    print(
        "AVG Character Accuracy % (raw/norm): "
        f"{summary['char_acc_raw_pct']}% / {summary['char_acc_norm_pct']}%"
    )
    print(f"AVG WER (raw/norm): {summary['wer_raw']} / {summary['wer_norm']}")

    results_path = ROOT / "results" / "results.md"
    examples = [
        {
            "image": r["image"],
            "gt_text": r["gt_text"],
            "pred_text": r["normalized_text"],
        }
        for r in rows[:5]
    ]
    _write_markdown(results_path, summary, examples, sample_count=len(rows))
    print(f"\nWrote {results_path}")


if __name__ == "__main__":
    run()
