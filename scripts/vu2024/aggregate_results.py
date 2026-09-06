"""Rebuild the Vu et al. (2024) Table 2 summary from the reproduction grid.

Each run writes `performance_table.csv` (precision/recall/F1 at every threshold in the
paper's seq(0, 1, 0.1) sweep) next to the Lightning CSV logs. The paper reports the best
F1, best precision and best recall *over the sweep*, so this picks the same way.

Usage:
    python scripts/vu2024/aggregate_results.py [--logs logs] [--out outputs/vu2024_table2.csv]
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Dict, Iterator, List, Optional

RUN_NAME = re.compile(r"^vu2024_(?P<condition>\w+?)_(?P<arch>alexnet|vgg16|resnet18)_(?P<tuning>frozen|ft)_e(?P<epochs>\d+)$")

CONDITION_LABELS = {
    "unbalanced": "Vietnam unbalanced",
    "balanced": "Vietnam balanced",
    "vietbelize": "Vietnam + Belize",
    "generalize": "Vietnam unbalanced -> Belize",
}
ARCH_LABELS = {"alexnet": "AlexNet", "vgg16": "VGG16", "resnet18": "ResNet18"}


def read_sweep(path: Path) -> List[Dict[str, float]]:
    with path.open() as handle:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(handle)]


def read_test_auroc(run_dir: Path) -> Optional[float]:
    """Pull the final logged test/auroc out of the Lightning CSV logger output."""
    for metrics in sorted(run_dir.glob("csv/version_*/metrics.csv")):
        with metrics.open() as handle:
            values = [row["test/auroc"] for row in csv.DictReader(handle) if row.get("test/auroc")]
        if values:
            return float(values[-1])
    return None


def iter_runs(logs_dir: Path) -> Iterator[Dict[str, object]]:
    for task_dir in sorted(logs_dir.glob("vu2024_*")):
        match = RUN_NAME.match(task_dir.name)
        if not match:
            continue
        for run_dir in sorted(task_dir.glob("runs/*")):
            sweep_path = run_dir / "performance_table.csv"
            if not sweep_path.exists():
                continue
            rows = read_sweep(sweep_path)
            best_f1 = max(rows, key=lambda r: r["f1"])
            # Ties on precision/recall are broken by F1, matching get_best_performance().
            best_precision = max(rows, key=lambda r: (r["precision"], r["f1"]))
            best_recall = max(rows, key=lambda r: (r["recall"], r["f1"]))
            yield {
                "condition": CONDITION_LABELS.get(match["condition"], match["condition"]),
                "architecture": ARCH_LABELS[match["arch"]],
                "fine_tuned": match["tuning"] == "ft",
                "n_epochs": int(match["epochs"]),
                "best_f1": best_f1["f1"],
                "f1_threshold": best_f1["threshold"],
                "precision_at_best_f1": best_f1["precision"],
                "recall_at_best_f1": best_f1["recall"],
                "tp_at_best_f1": int(best_f1["tp"]),
                "fp_at_best_f1": int(best_f1["fp"]),
                "best_precision": best_precision["precision"],
                "best_recall": best_recall["recall"],
                "auroc": read_test_auroc(run_dir),
                "run_dir": str(run_dir),
            }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=Path("logs"))
    parser.add_argument("--out", type=Path, default=Path("outputs/vu2024_table2.csv"))
    args = parser.parse_args()

    records = sorted(
        iter_runs(args.logs),
        key=lambda r: (r["condition"], r["architecture"], r["fine_tuned"], r["n_epochs"]),
    )
    if not records:
        raise SystemExit(f"No vu2024_* runs with a performance_table.csv under {args.logs}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    header = f"{'Condition':<28} {'Arch':<9} {'FT':<4} {'Ep':>3} {'F1':>6} {'Thr':>5} {'Prec':>6} {'Rec':>6} {'AUC':>6}"
    print(header)
    print("-" * len(header))
    for record in records:
        auroc = f"{record['auroc']:.3f}" if record["auroc"] is not None else "  -  "
        print(
            f"{record['condition']:<28} {record['architecture']:<9} "
            f"{'yes' if record['fine_tuned'] else 'no':<4} {record['n_epochs']:>3} "
            f"{record['best_f1']:>6.3f} {record['f1_threshold']:>5.1f} "
            f"{record['precision_at_best_f1']:>6.3f} {record['recall_at_best_f1']:>6.3f} {auroc:>6}"
        )

    print(f"\n{len(records)} runs -> {args.out}")
    print("\nBest F1 per condition:")
    for condition in dict.fromkeys(r["condition"] for r in records):
        subset = [r for r in records if r["condition"] == condition]
        best = max(subset, key=lambda r: r["best_f1"])
        print(
            f"  {condition:<28} F1={best['best_f1']:.3f} "
            f"({best['architecture']}, {best['n_epochs']} epochs, "
            f"{'fine-tuned' if best['fine_tuned'] else 'frozen'}, thr={best['f1_threshold']:.1f})"
        )


if __name__ == "__main__":
    main()
