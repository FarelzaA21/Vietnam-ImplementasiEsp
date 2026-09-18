import numpy as np

from src.features.acoustic_descriptors import FEATURE_ORDER, compute_feature_vector, extract


def test_extract_returns_expected_keys():
    sr = 16000
    t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False)
    y = 0.25 * np.sin(2 * np.pi * 400 * t)
    y = y.astype(np.float32)

    feats = extract(y, sr=sr)
    assert feats is not None
    assert "n_onsets" in feats
    assert "spec_centroid_hz" in feats
    assert "mfcc1" in feats


def test_compute_feature_vector_has_stable_length():
    sr = 16000
    t = np.linspace(0, 0.2, int(sr * 0.2), endpoint=False)
    y = np.concatenate([
        np.zeros(int(sr * 0.02), dtype=np.float32),
        0.5 * np.sin(2 * np.pi * 600 * t[: int(sr * 0.18)])
    ])
    vec = compute_feature_vector(y.astype(np.float32), sr=sr)

    assert vec.shape == (len(FEATURE_ORDER),)
    assert np.isfinite(vec).all()


def test_silent_clip_is_finite_zeros():
    vec = compute_feature_vector(np.zeros(8000, dtype=np.float32), sr=16000)
    assert vec.shape == (len(FEATURE_ORDER),)
    assert np.isfinite(vec).all()
    assert not vec.any()


def test_fill_keys_are_in_feature_order():
    from src.features.acoustic_descriptors import EVT_WINDOW_MS, FEATURE_FILL

    assert set(FEATURE_FILL) <= set(FEATURE_ORDER)
    assert EVT_WINDOW_MS == 500.0
    assert all(value == EVT_WINDOW_MS for value in FEATURE_FILL.values())


def test_single_onset_clip_uses_domain_fills():
    """One impulse: no inter-onset interval exists, and the envelope never decays 40 dB inside
    the event window on a short clip - both must come back as their documented fills."""
    sr = 16000
    y = np.zeros(sr, dtype=np.float32)
    y[4000:4000 + 40] = 0.9
    vec = compute_feature_vector(y, sr=sr)
    assert np.isfinite(vec).all()
    idx = {name: i for i, name in enumerate(FEATURE_ORDER)}
    assert vec[idx["ioi_mean_ms"]] == 0.0
    assert vec[idx["ioi_cv"]] == 0.0
