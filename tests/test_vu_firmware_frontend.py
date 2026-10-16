import shutil

import numpy as np
import pytest
import torch
import yaml

from scripts.vu2024_esp.make_golden import REPO_ROOT, build_cli, c_features, header_defines, quantize
from src.data.components.melspec_frontend import MelSpecFrontend

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")


def test_c_frontend_matches_python(tmp_path):
    d = header_defines()
    frontend = MelSpecFrontend(**yaml.safe_load((REPO_ROOT / "configs/data/vu2024_audio.yaml").read_text())["frontend"])
    samples = frontend.context_samples
    assert samples == int(d["CONTEXT_SAMPLES"])

    # Quiet noise, a loud tone and a near-clipping click: covers the low, mid and high int8 range.
    rng = np.random.default_rng(0)
    t = np.arange(samples) / frontend.sample_rate
    audio = 0.002 * rng.standard_normal(samples) + 0.3 * np.sin(2 * np.pi * 1500 * t) * (t > 3)
    audio[40000:40200] += 0.9 * rng.standard_normal(200)
    pcm = np.clip(np.round(audio * 32768), -32768, 32767).astype(np.int16)

    expected = frontend(torch.from_numpy(pcm.astype(np.float32) / 32768.0)).numpy()
    expected = quantize(expected, d["INPUT_SCALE"], int(d["INPUT_ZERO_POINT"]))
    got = c_features(build_cli(tmp_path), pcm, expected.shape)

    diff = np.abs(got.astype(int) - expected)
    assert diff.max() <= 1
    assert (diff > 0).mean() < 1e-3
