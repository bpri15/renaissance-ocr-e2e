from __future__ import annotations

from typing import Dict, Any

from jiwer import cer, wer


def compute_cer(ref: str, hyp: str) -> float:
    if not ref and not hyp:
        return 0.0
    return float(cer(ref, hyp))


def compute_wer(ref: str, hyp: str) -> float:
    if not ref and not hyp:
        return 0.0
    return float(wer(ref, hyp))


def compute_char_accuracy(ref: str, hyp: str) -> float:
    return 1.0 - compute_cer(ref, hyp)


def summarize_metrics(rows: list[Dict[str, Any]]) -> Dict[str, float]:
    if not rows:
        return {
            "cer_raw": 0.0,
            "cer_norm": 0.0,
            "char_acc_raw": 0.0,
            "char_acc_norm": 0.0,
        }

    def _avg(key: str) -> float:
        return sum(float(r[key]) for r in rows) / len(rows)

    return {
        "cer_raw": round(_avg("cer_raw"), 4),
        "cer_norm": round(_avg("cer_norm"), 4),
        "char_acc_raw": round(_avg("char_acc_raw"), 4),
        "char_acc_norm": round(_avg("char_acc_norm"), 4),
    }
