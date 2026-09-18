"""Late fusion of the Vu et al. (2024) CNN score with the 72 acoustic descriptors.

Feature sets follow the project's offline study: CNN only, descriptors only, CNN + descriptors.
Primary protocol: UrbanSound8K leave-one-fold-out (the ten official folds are fsID-disjoint,
i.e. provenance-grouped). External arm: fit on all of UrbanSound8K, score the Vu test set.

Usage:
    python scripts/vu2024_fusion/run_fusion.py [--root data/processed/vu2024_fusion] [--out outputs/vu2024_fusion]
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.acoustic_descriptors import FEATURE_ORDER

DESC_COLS = [f"d_{name}" for name in FEATURE_ORDER]
FEATURE_SETS = {
    "cnn": ["cnn_logit"],
    "descriptors": DESC_COLS,
    "cnn+descriptors": ["cnn_logit"] + DESC_COLS,
}
C_GRID = (0.01, 0.1, 1.0, 10.0)
TPR_TARGET = 0.95


def load_corpus(root: Path, name: str) -> pd.DataFrame:
    manifest = pd.read_csv(root / "manifests" / f"{name}.csv")
    scores = pd.read_csv(root / "cnn_scores" / f"{name}.csv")
    with np.load(root / "descriptors" / f"{name}.npz", allow_pickle=False) as bundle:
        paths = list(bundle["paths"])
        features = bundle["features"]
    desc = pd.DataFrame(features, columns=DESC_COLS)
    desc.insert(0, "file", paths)
    df = manifest.merge(scores[["file", "logit"]].rename(columns={"logit": "cnn_logit"}), on="file", how="inner")
    df = df.merge(desc, on="file", how="inner")
    if len(df) != len(manifest):
        warnings.warn(f"{name}: {len(manifest) - len(df)} manifest rows lacked scores or descriptors")
    return df


def make_lr(C: float) -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(C=C, class_weight="balanced", max_iter=5000))])


def make_hgb() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(class_weight="balanced", max_iter=300, learning_rate=0.05, random_state=0)


def fit_lr_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> Pipeline:
    """Choose C by grouped inner CV on AUROC, then refit on everything."""
    best_C, best_auc = C_GRID[0], -1.0
    n_splits = min(5, len(np.unique(groups)))
    for C in C_GRID:
        oof = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
            oof[te] = make_lr(C).fit(X[tr], y[tr]).decision_function(X[te])
        auc = roc_auc_score(y, oof)
        if auc > best_auc:
            best_C, best_auc = C, auc
    return make_lr(best_C).fit(X, y)


def score(model, X: np.ndarray) -> np.ndarray:
    return model.decision_function(X) if hasattr(model, "decision_function") else model.predict_proba(X)[:, 1]


def tpr_threshold(scores_pos: np.ndarray, tpr: float = TPR_TARGET) -> float:
    """Threshold that keeps `tpr` of the given positives."""
    return float(np.quantile(scores_pos, 1.0 - tpr))


def fpr_at_tpr(y: np.ndarray, s: np.ndarray, tpr: float = TPR_TARGET) -> float:
    fpr, tpr_curve, _ = roc_curve(y, s)
    return float(np.interp(tpr, tpr_curve, fpr))


def best_f1_sweep(y: np.ndarray, p: np.ndarray) -> tuple[float, float, float, float]:
    best = (0.0, 0.0, 0.0, 0.0)
    for t in np.arange(0.0, 1.01, 0.1):
        pred = p >= t
        tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        if f1 > best[0]:
            best = (f1, float(t), pr, rc)
    return best


def lofo_urbansound(df: pd.DataFrame, out_dir: Path) -> None:
    y = df["label"].to_numpy(); groups = df["group"].to_numpy(); folds = df["fold"].to_numpy()
    metrics, profile = [], []
    for model_name in ("lr", "hgb"):
        for set_name, cols in FEATURE_SETS.items():
            X = df[cols].to_numpy(dtype=np.float64)
            oof = np.zeros(len(y)); fired = np.zeros(len(y), dtype=bool)
            for fold in sorted(np.unique(folds)):
                tr, te = folds != fold, folds == fold
                model = fit_lr_cv(X[tr], y[tr], groups[tr]) if model_name == "lr" else make_hgb().fit(X[tr], y[tr])
                s_tr, s_te = score(model, X[tr]), score(model, X[te])
                thr = tpr_threshold(s_tr[y[tr] == 1])
                oof[te] = s_te
                fired[te] = s_te >= thr
            auc = roc_auc_score(y, oof)
            fpr95 = fpr_at_tpr(y, oof)
            tpr_at_thr = float(fired[y == 1].mean()); fpr_at_thr = float(fired[y == 0].mean())
            metrics.append({"model": model_name, "features": set_name, "auroc": auc, "fpr_at_tpr95": fpr95,
                            "tpr_at_fold_thr": tpr_at_thr, "fpr_at_fold_thr": fpr_at_thr})
            for cls, sub in df.groupby("class"):
                if cls == "gun_shot":
                    continue
                profile.append({"model": model_name, "features": set_name, "class": cls,
                                "false_alarm_rate": float(fired[sub.index].mean()), "n": len(sub)})
            print(f"  LOFO {model_name:3s} {set_name:16s} AUROC={auc:.4f}  FPR@TPR95={fpr95:.4f}  "
                  f"(fold-thr: TPR={tpr_at_thr:.3f} FPR={fpr_at_thr:.3f})")
    pd.DataFrame(metrics).to_csv(out_dir / "lofo_metrics.csv", index=False)
    pd.DataFrame(profile).to_csv(out_dir / "false_alarm_profile.csv", index=False)


def external_vu_test(urban: pd.DataFrame, vu_test: pd.DataFrame, vu_valid: pd.DataFrame, out_dir: Path) -> None:
    rows = []
    y_t = vu_test["label"].to_numpy(); y_u = urban["label"].to_numpy(); y_v = vu_valid["label"].to_numpy()
    for set_name, cols in FEATURE_SETS.items():
        Xu, Xt, Xv = (d[cols].to_numpy(dtype=np.float64) for d in (urban, vu_test, vu_valid))
        # fuser fit on all of UrbanSound8K, applied to the Vu test set
        model = fit_lr_cv(Xu, y_u, urban["group"].to_numpy())
        p = model.predict_proba(Xt)[:, 1]
        f1, thr, pr, rc = best_f1_sweep(y_t, p)
        rows.append({"arm": "urban->vu_test", "features": set_name, "auroc": roc_auc_score(y_t, p),
                     "best_f1": f1, "thr": thr, "precision": pr, "recall": rc, "n_pos": int(y_t.sum())})
        # reverse: fit on the 145-clip Vu validation split, applied to UrbanSound8K
        model_v = fit_lr_cv(Xv, y_v, vu_valid["group"].to_numpy())
        rows.append({"arm": "vu_valid->urban", "features": set_name, "auroc": roc_auc_score(y_u, score(model_v, Xu)),
                     "best_f1": np.nan, "thr": np.nan, "precision": np.nan, "recall": np.nan, "n_pos": int(y_u.sum())})
    # the raw CNN, no fitting at all
    for arm, d, yy in (("raw_cnn vu_test", vu_test, y_t), ("raw_cnn urban", urban, y_u)):
        p = 1 / (1 + np.exp(-d["cnn_logit"].to_numpy()))
        f1, thr, pr, rc = best_f1_sweep(yy, p)
        rows.append({"arm": arm, "features": "cnn (raw)", "auroc": roc_auc_score(yy, p), "best_f1": f1, "thr": thr,
                     "precision": pr, "recall": rc, "n_pos": int(yy.sum())})
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "external_metrics.csv", index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def lr_coefficients(urban: pd.DataFrame, out_dir: Path) -> None:
    cols = FEATURE_SETS["cnn+descriptors"]
    model = fit_lr_cv(urban[cols].to_numpy(dtype=np.float64), urban["label"].to_numpy(), urban["group"].to_numpy())
    coef = pd.DataFrame({"feature": cols, "coef_standardized": model.named_steps["lr"].coef_[0]})
    coef["abs"] = coef["coef_standardized"].abs()
    coef = coef.sort_values("abs", ascending=False).drop(columns="abs")
    coef.to_csv(out_dir / "lr_coefficients.csv", index=False)
    print("\ntop |coef| (LR on standardized cnn+descriptors, all UrbanSound8K):")
    print(coef.head(15).to_string(index=False, float_format=lambda v: f"{v:+.3f}"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/processed/vu2024_fusion"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--variant", default=None, help="manifest/descriptor/score suffix, e.g. p075")
    args = parser.parse_args()
    suffix = f"_{args.variant}" if args.variant else ""
    args.out = args.out or Path(f"outputs/vu2024_fusion{suffix}")
    args.out.mkdir(parents=True, exist_ok=True)

    urban = load_corpus(args.root, f"urbansound8k{suffix}")
    vu_test = load_corpus(args.root, f"vu_test{suffix}")
    vu_valid = load_corpus(args.root, f"vu_valid{suffix}")
    print(f"urbansound8k {len(urban)} rows ({int(urban.label.sum())} gun_shot) | vu_test {len(vu_test)} ({int(vu_test.label.sum())}) | vu_valid {len(vu_valid)} ({int(vu_valid.label.sum())})\n")

    print("== UrbanSound8K leave-one-fold-out ==")
    lofo_urbansound(urban, args.out)
    print("\n== false-alarm profile at the fold threshold (TPR 95% on train) ==")
    prof = pd.read_csv(args.out / "false_alarm_profile.csv")
    pivot = prof[prof.model == "lr"].pivot(index="class", columns="features", values="false_alarm_rate")
    print(pivot[["cnn", "descriptors", "cnn+descriptors"]].sort_values("cnn", ascending=False).to_string(float_format=lambda v: f"{v:.3f}"))
    print("\n== external arms ==")
    external_vu_test(urban, vu_test, vu_valid, args.out)
    lr_coefficients(urban, args.out)
    print(f"\nwrote {args.out}/")


if __name__ == "__main__":
    main()
