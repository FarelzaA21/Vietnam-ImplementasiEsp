"""Side-by-side comparison of the reproduction grid against Vu et al. (2024) Table 2.

Table 2 reports, for each (training data x fine-tuned) cell, the best score achieved over
every architecture, epoch count and threshold that were tried. This script collapses the
grid the same way so the two are directly comparable, then reports the delta.

Usage:
    python scripts/vu2024/aggregate_results.py          # writes outputs/vu2024_table2.csv
    python scripts/vu2024/compare_to_paper.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

Cell = Tuple[str, bool]


def load_reproduction(path: Path) -> Dict[Cell, dict]:
    """Collapse per-run rows to the best F1 per (condition, fine_tuned), as Table 2 does."""
    best: Dict[Cell, dict] = {}
    with path.open() as handle:
        for row in csv.DictReader(handle):
            key: Cell = (row["condition"], row["fine_tuned"] == "True")
            row["best_f1"] = float(row["best_f1"])
            if key not in best or row["best_f1"] > best[key]["best_f1"]:
                best[key] = row
    return best


def load_paper(path: Path) -> Dict[Cell, dict]:
    with path.open() as handle:
        return {(row["condition"], row["fine_tuned"] == "True"): row for row in csv.DictReader(handle)}


def fmt(value: Optional[str], width: int = 5) -> str:
    if value in (None, ""):
        return "-".rjust(width)
    return f"{float(value):.2f}".rjust(width)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reproduced", type=Path, default=Path("outputs/vu2024_table2.csv"))
    parser.add_argument("--paper", type=Path, default=Path("scripts/vu2024/paper_table2.csv"))
    args = parser.parse_args()

    reproduced = load_reproduction(args.reproduced)
    paper = load_paper(args.paper)

    header = (
        f"{'Training data':<30}{'FT':<5}"
        f"{'F1 paper':>9}{'F1 ours':>9}{'delta':>8}   "
        f"{'arch paper':>11}{'arch ours':>11}   {'ep':>3}/{'ep':<3} {'thr':>5}"
    )
    print(header)
    print("-" * len(header))

    rows_out: List[dict] = []
    for key, published in paper.items():
        condition, fine_tuned = key
        ours = reproduced.get(key)
        if ours is None:
            print(
                f"{condition:<30}{'yes' if fine_tuned else 'no':<5}"
                f"{fmt(published['paper_f1'], 9)}{'n/a':>9}{'':>8}   (no runs yet)"
            )
            continue
        delta = ours["best_f1"] - float(published["paper_f1"])
        print(
            f"{condition:<30}{'yes' if fine_tuned else 'no':<5}"
            f"{fmt(published['paper_f1'], 9)}{ours['best_f1']:>9.2f}{delta:>+8.2f}   "
            f"{published['paper_arch']:>11}{ours['architecture']:>11}   "
            f"{published['paper_epochs']:>3}/{ours['n_epochs']:<3} {float(ours['f1_threshold']):>5.1f}"
        )
        rows_out.append(
            {
                "condition": condition,
                "fine_tuned": fine_tuned,
                "paper_f1": published["paper_f1"],
                "our_f1": round(ours["best_f1"], 4),
                "delta_f1": round(delta, 4),
                "paper_precision": published["paper_precision"],
                "our_precision": round(float(ours["precision_at_best_f1"]), 4),
                "paper_recall": published["paper_recall"],
                "our_recall": round(float(ours["recall_at_best_f1"]), 4),
                "paper_auc": published["paper_auc"],
                "our_auc": ours["auroc"],
                "paper_arch": published["paper_arch"],
                "our_arch": ours["architecture"],
                "paper_epochs": published["paper_epochs"],
                "our_epochs": ours["n_epochs"],
                "our_threshold": ours["f1_threshold"],
            }
        )

    out_path = args.reproduced.parent / "vu2024_paper_comparison.csv"
    if rows_out:
        with out_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows_out[0]))
            writer.writeheader()
            writer.writerows(rows_out)
        deltas = [abs(r["delta_f1"]) for r in rows_out]
        print(f"\nmean |delta F1| = {sum(deltas) / len(deltas):.3f}   max = {max(deltas):.3f}")
        print(f"{len(rows_out)} cells -> {out_path}")


if __name__ == "__main__":
    main()
