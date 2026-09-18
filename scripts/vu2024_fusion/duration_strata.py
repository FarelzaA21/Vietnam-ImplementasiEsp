"""Duration-stratified check on UrbanSound8K: does the descriptor signal survive where clip
length cannot help?

`gun_shot` clips in UrbanSound8K are short excerpts (median 1.5 s) while most confusers are
full 4 s slices, so duration alone separates them (AUROC ~0.92). This re-runs the
leave-one-fold-out logistic-regression fuser inside duration bands where that shortcut is
gone and reports AUROC per band for duration alone, descriptors, and the CNN.

Usage:
    python scripts/vu2024_fusion/duration_strata.py [--variant p075] [--out outputs/vu2024_fusion_p075/duration_strata.csv]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_fusion import FEATURE_SETS, fit_lr_cv, load_corpus, score  # noqa: E402

BANDS = ((0.75, 1.5), (1.5, 2.5), (2.5, 3.9), (0.75, 3.9), (3.9, 4.01), (0.0, 99.0))


def lofo_auroc(sub: pd.DataFrame, cols: list[str]) -> float:
    y = sub.label.to_numpy(); groups = sub.group.to_numpy(); folds = sub.fold.to_numpy()
    X = sub[cols].to_numpy(dtype=float); oof = np.zeros(len(y)); scored = np.zeros(len(y), dtype=bool)
    for fold in np.unique(folds):
        tr, te = folds != fold, folds == fold
        if y[tr].sum() < 5 or te.sum() == 0:
            continue
        oof[te] = score(fit_lr_cv(X[tr], y[tr], groups[tr]), X[te]); scored[te] = True
    return roc_auc_score(y[scored], oof[scored]) if len(np.unique(y[scored])) == 2 else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/processed/vu2024_fusion"))
    parser.add_argument("--variant", default="p075")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    suffix = f"_{args.variant}" if args.variant else ""
    out = args.out or Path(f"outputs/vu2024_fusion{suffix}/duration_strata.csv")

    meta = pd.read_csv("data/Urbansound8K/UrbanSound8K.csv")
    meta["dur"] = meta.end - meta.start
    meta["file"] = [str((Path("data/Urbansound8K") / f"fold{f}" / n).resolve()) for f, n in zip(meta.fold, meta.slice_file_name)]
    df = load_corpus(args.root, f"urbansound8k{suffix}").merge(meta[["file", "dur"]], on="file")

    rows = []
    for lo, hi in BANDS:
        sub = df[(df.dur >= lo) & (df.dur < hi)]
        n_pos = int(sub.label.sum())
        row = {"band": f"[{lo}, {hi})", "n": len(sub), "n_gunshot": n_pos}
        if n_pos >= 20 and sub.label.nunique() == 2:
            row["duration_alone"] = roc_auc_score(sub.label, -sub.dur)
            for name, cols in FEATURE_SETS.items():
                row[name] = lofo_auroc(sub, cols)
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
