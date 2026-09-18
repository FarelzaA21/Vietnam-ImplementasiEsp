import numpy as np
import pytest

from src.features.seewave_spectrogram import (
    IMAGE_SIZE,
    RenderConfig,
    level_bounds,
    render,
    spectro_colors,
    spectro_db,
    stft_magnitude,
)


def _impulse(sr: int = 16000, seconds: float = 3.0, at: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1e-3, int(sr * seconds)).astype(np.float32)
    start = int(sr * at)
    y[start : start + 200] += np.hanning(200) * 0.9
    return y


def test_palette_matches_seewave_structure():
    lut = spectro_colors(30)
    assert lut.shape == (30, 3)
    assert tuple(lut[0]) == (255, 255, 255)  # first level is white (saturation 0)
    assert lut[9][2] == 255 and lut[9][0] < 120  # end of the white->blue segment
    assert lut[10][1] > 100 and lut[10][0] == 0 and lut[10][2] < 40  # dark green (v = 0.5)
    assert lut[29][0] == 255 and lut[29][1] < 60  # red


def test_stft_frame_count_and_normalisation():
    y = _impulse()
    mag = stft_magnitude(y, 512)
    assert mag.shape == (256, (len(y) - 512) // 512 + 1)
    assert mag.max() == pytest.approx(1.0)


def test_spectro_db_keeps_65_bins_and_bounds_are_rounded():
    y = _impulse()
    cfg = RenderConfig()
    db, freqs = spectro_db(y, 16000, cfg)
    assert db.shape[0] == 65 and freqs[0] == 0.0 and freqs[-1] == 2000.0
    floor, ceiling = level_bounds(db, cfg)
    assert ceiling == float(np.round(np.max(db[np.isfinite(db)])))
    assert floor == ceiling - 30


def test_render_geometry_and_determinism(tmp_path):
    y = _impulse(at=1.0, seconds=3.0)
    cfg = RenderConfig()
    image = render(y, 16000, cfg)
    assert image.size == (IMAGE_SIZE, IMAGE_SIZE) and image.mode == "RGB"
    arr = np.asarray(image)
    top, bottom, left, right = cfg.frame_box
    # nothing painted outside the frame
    outside = np.ones(arr.shape[:2], dtype=bool)
    outside[top:bottom, left:right] = False
    assert (arr[outside] == 255).all()
    # the impulse at 1 s of 3 s lands in the left third of the fill region (the fill box
    # overlaps the inner frame pixel by design, so look strictly inside it)
    inner = arr[cfg.box[0] + 1 : cfg.box[1] - 1, cfg.box[2] + 1 : cfg.box[3] - 1]
    drawn_cols = (inner < 200).any(axis=2).sum(axis=0)
    peak_col = int(np.argmax(drawn_cols))
    assert 0.25 < peak_col / inner.shape[1] < 0.42
    # deterministic
    assert np.array_equal(arr, np.asarray(render(y, 16000, cfg)))
    out = tmp_path / "x.jpg"
    render(y, 16000, cfg, out)
    assert out.exists() and out.stat().st_size > 1000
