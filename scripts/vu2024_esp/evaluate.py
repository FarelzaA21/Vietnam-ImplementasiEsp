"""Compare the AlexNet teacher with ESP32 students on every Vu split, under one rule.

Threshold-free: ROC-AUC and average precision. At an operating point: the threshold is
picked on `valid` (highest F1; ties go to the higher threshold, i.e. fewer false alarms)
and applied unchanged to the test splits - never tuned on a test split.

Sources:
  * the teacher: `teacher_logit` already in the manifests,
  * students: Lightning checkpoints (`--ckpt`, globs allowed), scored here in fp32,
  * any other scorer (e.g. the int8 TFLite model): `--scores name=path.csv` with columns
    `file, split, score`.

Usage:
    python scripts/vu2024_esp/evaluate.py --ckpt 'logs/vu2024_tiny_kd/multiruns/*/*/checkpoints/*.ckpt' \
        [--scores int8=outputs/vu2024_esp/int8_scores.csv] [--out outputs/vu2024_esp/metrics.csv]
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
import yaml
from omegaconf import OmegaConf
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from scripts.vu2024_esp.thresholds import pick_threshold  # noqa: E402
from src.data.components.vu2024_audio_dataset import VuAudioDataset  # noqa: E402

MANIFEST_DIR = REPO_ROOT / "data" / "processed" / "vu2024_esp" / "manifests"
SPLITS = ("valid", "test_clips", "test_windows")
DATA_YAML = REPO_ROOT / "configs" / "data" / "vu2024_audio.yaml"


def load_student(ckpt: Path, device: str) -> torch.nn.Module:
    """Rebuild the student from its run's resolved config and load the checkpoint's `net.*`."""
    cfg = OmegaConf.load(ckpt.parent.parent / ".hydra" / "config.yaml")
    net = hydra.utils.instantiate(cfg.model.net)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    net.load_state_dict({k[len("net.") :]: v for k, v in state.items() if k.startswith("net.")}, strict=True)
    return net.to(device).eval()


@torch.no_grad()
def score_split(net: torch.nn.Module, dataset: VuAudioDataset, device: str, batch_size: int = 64) -> np.ndarray:
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=8)
    return np.concatenate([net(x.to(device)).float().cpu().numpy() for x, _, _ in loader])


def split_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    pred = scores >= threshold
    tp = int((pred & (labels == 1)).sum())
    fp = int((pred & (labels == 0)).sum())
    fn = int((~pred & (labels == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n": len(labels),
        "positives": int(labels.sum()),
        "auc": roc_auc_score(labels, scores),
        "ap": average_precision_score(labels, scores),
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    }


def evaluate(name: str, tables: dict[str, pd.DataFrame]) -> list[dict]:
    """`tables[split]` holds `label, score` in manifest order."""
    threshold = pick_threshold(tables["valid"].label.to_numpy(), tables["valid"].score.to_numpy())
    return [
        {"model": name, "split": split, **split_metrics(t.label.to_numpy(), t.score.to_numpy(), threshold)}
        for split, t in tables.items()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", action="append", default=[], help="student checkpoint(s); globs allowed")
    parser.add_argument("--scores", action="append", default=[], help="name=path.csv with file, split, score")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "vu2024_esp" / "metrics.csv")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    manifests = {split: pd.read_csv(MANIFEST_DIR / f"{split}.csv") for split in SPLITS}
    rows = evaluate("teacher_alexnet", {s: m.assign(score=m.teacher_logit) for s, m in manifests.items()})

    frontend = yaml.safe_load(DATA_YAML.read_text())["frontend"]
    datasets = {split: VuAudioDataset(str(MANIFEST_DIR / f"{split}.csv"), frontend) for split in SPLITS}
    ckpts = sorted({Path(p) for pattern in args.ckpt for p in glob.glob(pattern)})
    for ckpt in ckpts:
        cfg = yaml.safe_load((ckpt.parent.parent / ".hydra" / "config.yaml").read_text())
        name = f"student_alpha{cfg['model']['alpha']}_seed{cfg['seed']}"
        net = load_student(ckpt, args.device)
        tables = {s: manifests[s].assign(score=score_split(net, datasets[s], args.device)) for s in SPLITS}
        rows += evaluate(name, tables)

    for spec in args.scores:
        name, path = spec.split("=", 1)
        scores = pd.read_csv(path)
        tables = {
            s: manifests[s][["file", "label"]].merge(scores[scores.split == s][["file", "score"]], on="file", how="inner")
            for s in SPLITS
        }
        for s in SPLITS:
            if len(tables[s]) != len(manifests[s]):
                raise ValueError(f"{name}: {len(tables[s])}/{len(manifests[s])} {s} clips scored")
        rows += evaluate(name, tables)

    result = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False, float_format="%.4f")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(result[["model", "split", "positives", "auc", "ap", "tp", "fp", "fn", "precision", "recall", "f1"]].round(3))
    print(f"wrote {args.out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
