"""Rebuild the Vu et al. (2024) Table 2 summary from the reproduction grid.

Each run writes `performance_table.csv` (precision/recall/F1 at every threshold in the
paper's seq(0, 1, 0.1) sweep) next to the Lightning CSV logs, and Hydra writes the resolved
config to `.hydra/config.yaml`. Runs are identified from that config, so single runs
(`logs/<task>/runs/<ts>/`) and sweeps (`logs/<task>/multiruns/<ts>/<job>/`) are read alike.

The paper reports the best F1, best precision and best recall *over the sweep*, so this
picks the same way.

Usage:
    python scripts/vu2024/aggregate_results.py [--logs logs] [--out outputs/vu2024_table2.csv]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import yaml

ARCH_LABELS = {"alexnet": "AlexNet", "vgg16": "VGG16", "resnet18": "ResNet18"}


def condition_of(train_dir: str, test_dir: str) -> Optional[str]:
    """Name the paper's training-data condition from the (unresolved) data paths."""
    if "imagesbelize" in test_dir:
        return "Vietnam unbalanced -> Belize"
    if "imagesvietnam_belize" in train_dir:
        return "Vietnam + Belize"
    if "imagesvietnamunbalanced" in train_dir:
        return "Vietnam unbalanced"
    if "imagesvietnam" in train_dir:
        return "Vietnam balanced"
    return None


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
    for sweep_path in sorted(logs_dir.glob("vu2024*/**/performance_table.csv")):
        run_dir = sweep_path.parent
        config_path = run_dir / ".hydra" / "config.yaml"
        if not config_path.exists():
            continue
        with config_path.open() as handle:
            cfg = yaml.safe_load(handle)

        condition = condition_of(str(cfg["data"]["train_dir"]), str(cfg["data"]["test_dir"]))
        if condition is None:
            continue

        rows = read_sweep(sweep_path)
        best_f1 = max(rows, key=lambda r: r["f1"])
        # Ties on precision/recall are broken by F1, matching get_best_performance().
        best_precision = max(rows, key=lambda r: (r["precision"], r["f1"]))
        best_recall = max(rows, key=lambda r: (r["recall"], r["f1"]))
        yield {
            "condition": condition,
            "architecture": ARCH_LABELS[cfg["model"]["net"]["architecture"]],
            "fine_tuned": bool(cfg["model"]["net"]["unfreeze"]),
            "n_epochs": int(cfg["trainer"]["max_epochs"]),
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

    # One run per (condition, architecture, fine-tuned, epochs): the newest wins, so an
    # older attempt left behind in logs/ cannot inflate a "best over the sweep" cell.
    latest: Dict[tuple, Dict[str, object]] = {}
    duplicates = 0
    for record in iter_runs(args.logs):
        key = (record["condition"], record["architecture"], record["fine_tuned"], record["n_epochs"])
        if key in latest:
            duplicates += 1
            if Path(record["run_dir"]).stat().st_mtime <= Path(latest[key]["run_dir"]).stat().st_mtime:
                continue
        latest[key] = record
    records = sorted(latest.values(), key=lambda r: (r["condition"], r["architecture"], r["fine_tuned"], r["n_epochs"]))
    if not records:
        raise SystemExit(f"No vu2024* runs with a performance_table.csv under {args.logs}")
    if duplicates:
        print(f"note: {duplicates} older duplicate run(s) skipped; newest kept per config\n")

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
