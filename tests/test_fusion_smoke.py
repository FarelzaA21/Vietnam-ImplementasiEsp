import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.acoustic_descriptors import FEATURE_ORDER


def _write_corpus(root: Path, name: str, n: int, n_folds: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    label = (rng.random(n) < 0.3).astype(int)
    desc = rng.normal(size=(n, len(FEATURE_ORDER))).astype(np.float32)
    desc[:, 0] += 2.0 * label  # one informative descriptor
    logit = rng.normal(size=n) + 1.5 * label
    files = [str(root / f"{name}_{i}.wav") for i in range(n)]
    (root / "manifests").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "file": files, "corpus": name, "label": label,
        "class": np.where(label == 1, "gun_shot", "other"),
        "group": rng.integers(0, n // 3 + 1, size=n), "fold": rng.integers(1, n_folds + 1, size=n),
        "image": files,
    }).to_csv(root / "manifests" / f"{name}.csv", index=False)
    (root / "cnn_scores").mkdir(exist_ok=True)
    pd.DataFrame({"file": files, "logit": logit, "probability": 1 / (1 + np.exp(-logit))}).to_csv(root / "cnn_scores" / f"{name}.csv", index=False)
    (root / "descriptors").mkdir(exist_ok=True)
    np.savez(root / "descriptors" / f"{name}.npz", key=np.array("x"), features=desc, paths=np.array(files), feature_order=np.array(FEATURE_ORDER))


def test_run_fusion_end_to_end(tmp_path):
    _write_corpus(tmp_path, "urbansound8k", 240, n_folds=3, seed=1)
    _write_corpus(tmp_path, "vu_test", 60, n_folds=1, seed=2)
    _write_corpus(tmp_path, "vu_valid", 40, n_folds=1, seed=3)
    out = tmp_path / "out"
    result = subprocess.run(
        [sys.executable, "scripts/vu2024_fusion/run_fusion.py", "--root", str(tmp_path), "--out", str(out)],
        capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1],
    )
    assert result.returncode == 0, result.stderr[-2000:]
    for name in ("lofo_metrics.csv", "false_alarm_profile.csv", "external_metrics.csv", "lr_coefficients.csv"):
        assert (out / name).exists()
    lofo = pd.read_csv(out / "lofo_metrics.csv")
    assert set(lofo["features"]) == {"cnn", "descriptors", "cnn+descriptors"}
    assert lofo["auroc"].between(0, 1).all()
