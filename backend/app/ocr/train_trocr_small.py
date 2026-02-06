from __future__ import annotations

import csv
import os
import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from jiwer import cer, wer
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    Trainer,
    TrainingArguments,
)


@dataclass
class Sample:
    image_path: Path
    text: str


class OcrDataset(Dataset):
    def __init__(self, samples: List[Sample], processor: TrOCRProcessor):
        self.samples = samples
        self.processor = processor

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        image = Image.open(sample.image_path).convert("RGB")
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze(0)
        labels = self.processor.tokenizer(
            sample.text,
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt",
        ).input_ids.squeeze(0)
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        return {"pixel_values": pixel_values, "labels": labels}


def load_samples(images_dir: Path, gt_csv: Path) -> List[Sample]:
    samples: List[Sample] = []
    with gt_csv.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image_name = (row.get("image") or "").strip()
            gt_text = (row.get("gt_text") or "").strip()
            if not image_name:
                continue
            image_path = images_dir / image_name
            if image_path.exists():
                samples.append(Sample(image_path=image_path, text=gt_text))
    return samples


def compute_metrics(eval_pred):
    processor = compute_metrics.processor
    pred_ids = eval_pred.predictions
    if isinstance(pred_ids, (tuple, list)) and len(pred_ids) > 0:
        pred_ids = pred_ids[0]
    pred_ids = np.asarray(pred_ids)
    if pred_ids.ndim == 3:
        pred_ids = np.argmax(pred_ids, axis=-1)
    elif pred_ids.ndim > 3:
        pred_ids = pred_ids.reshape(pred_ids.shape[0], -1)

    label_ids = np.asarray(eval_pred.label_ids)
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

    pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.batch_decode(label_ids, skip_special_tokens=True)

    if not label_str:
        return {"cer": 0.0, "char_accuracy": 0.0, "char_accuracy_pct": 0.0, "wer": 0.0}

    errors = [cer(ref, hyp) for ref, hyp in zip(label_str, pred_str)]
    word_errors = [wer(ref, hyp) for ref, hyp in zip(label_str, pred_str)]
    avg_cer = sum(errors) / len(errors)
    avg_wer = sum(word_errors) / len(word_errors)
    return {
        "cer": round(float(avg_cer), 4),
        "char_accuracy": round(float(1.0 - avg_cer), 4),
        "char_accuracy_pct": round(float((1.0 - avg_cer) * 100), 1),
        "wer": round(float(avg_wer), 4),
    }


def write_summary(results_path: Path, metrics: Dict[str, float]) -> None:
    results_path.parent.mkdir(parents=True, exist_ok=True)
    lines = results_path.read_text().splitlines() if results_path.exists() else []
    header = "## TrOCR Tiny Fine-Tuning (IIIT5K)"
    block = [
        header,
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| cer | {metrics.get('eval_cer', '')} |",
        f"| char_accuracy | {metrics.get('eval_char_accuracy', '')} |",
        f"| char_accuracy_pct | {metrics.get('eval_char_accuracy_pct', '')}% |",
        f"| wer | {metrics.get('eval_wer', '')} |",
        "",
        f"Character Accuracy (1 - CER): {metrics.get('eval_char_accuracy_pct', '')}%",
        "",
    ]

    if header in lines:
        start = lines.index(header)
        end = start + 1
        while end < len(lines) and lines[end].strip() != "##":
            if lines[end].startswith("## ") and end != start:
                break
            end += 1
        new_lines = lines[:start] + block + lines[end:]
    else:
        new_lines = lines + [""] + block

    results_path.write_text("\n".join(new_lines).rstrip() + "\n")


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    train_images = root / "data" / "train" / "images"
    train_csv = root / "data" / "train" / "gt.csv"
    val_images = root / "data" / "val" / "images"
    val_csv = root / "data" / "val" / "gt.csv"

    if not train_images.exists() or not train_csv.exists():
        raise SystemExit("Training data not found.")
    if not val_images.exists() or not val_csv.exists():
        raise SystemExit("Validation data not found.")

    model_name = os.getenv("TROCR_MODEL_NAME", "microsoft/trocr-base-printed")
    processor = TrOCRProcessor.from_pretrained(model_name)
    model = VisionEncoderDecoderModel.from_pretrained(model_name)
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.eos_token_id = processor.tokenizer.sep_token_id

    # Freeze encoder to reduce overfitting on small datasets.
    for param in model.encoder.parameters():
        param.requires_grad = False

    train_samples = load_samples(train_images, train_csv)
    val_samples = load_samples(val_images, val_csv)

    train_dataset = OcrDataset(train_samples, processor)
    val_dataset = OcrDataset(val_samples, processor)

    output_dir = root / "backend" / "app" / "ocr" / "checkpoints" / "trocr-small"

    sig = inspect.signature(TrainingArguments.__init__)
    kwargs = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "max_steps": 200,
        "save_steps": 50,
        "logging_steps": 10,
        "learning_rate": 1e-5,
        "report_to": [],
        "remove_unused_columns": False,
        "fp16": False,
    }
    if "predict_with_generate" in sig.parameters:
        kwargs["predict_with_generate"] = True
    if "generation_max_length" in sig.parameters:
        kwargs["generation_max_length"] = 64
    if "evaluation_strategy" in sig.parameters:
        kwargs["evaluation_strategy"] = "steps"
    if "eval_steps" in sig.parameters:
        kwargs["eval_steps"] = 50
    if "do_eval" in sig.parameters:
        kwargs["do_eval"] = True
    if "evaluate_during_training" in sig.parameters:
        kwargs["evaluate_during_training"] = True

    args = TrainingArguments(**kwargs)

    compute_metrics.processor = processor

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    try:
        eval_metrics = trainer.evaluate()
    except Exception as exc:  # noqa: BLE001
        print(f"Evaluation failed: {exc}")
        eval_metrics = {}
    trainer.save_model(str(output_dir))
    processor.save_pretrained(str(output_dir))

    results_path = root / "results" / "results.md"
    print("TARGET METRIC: Character Accuracy (1 - CER)")
    if eval_metrics:
        cer_val = eval_metrics.get("eval_cer")
        char_acc = eval_metrics.get("eval_char_accuracy")
        wer_val = eval_metrics.get("eval_wer")
        if cer_val is not None:
            print(f"Validation CER: {cer_val}")
        if char_acc is not None:
            print(f"Validation Character Accuracy: {char_acc * 100:.1f}%")
        if wer_val is not None:
            print(f"Validation WER: {wer_val}")
    else:
        print("Validation metrics unavailable (evaluation failed).")
    write_summary(results_path, eval_metrics)
    print(f"Wrote summary to {results_path}")


if __name__ == "__main__":
    main()
