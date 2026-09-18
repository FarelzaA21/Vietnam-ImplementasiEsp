"""Re-implementation of the spectrogram images Vu et al. (2024) fed their CNNs.

The authors rendered every clip with R's seewave (2.2.x):

    seewave::spectro(wave, flim = c(0, 2), noisereduction = 1, scale = FALSE, grid = FALSE,
                     axisX = FALSE, axisY = FALSE, tlab = "", flab = "")

inside `jpeg(..., res = 50)` (480 x 480 px, macOS Quartz encoder). Everything below is
transcribed from `seewave.r` (functions spectro, stdft, filled.contour.modif2, spectro.colors):

    step   <- seq(1, n + 1 - wl, wl)                 # wl = 512, ovlp = 0, Hanning window
    z      <- stdft(...)                              # 2*Mod(fft)/wl, then z / max(z)
    noise  <- apply(z, MARGIN = 1, FUN = median)      # each frequency row's median over time
    z      <- abs(z - noise)                          # NOTE abs(): nothing is blanked here
    z      <- z[(0:64) + 1, ]                         # flim = c(0, 2) kHz keeps 65 bins
    z      <- 20 * log10(z)
    maxz   <- round(max(z))
    collevels <- seq(maxz - 30, maxz, by = 1)         # 30 colour bands; outside -> unfilled
    .filled.contour(X, Y, t(z), collevels, col = spectro.colors(30)); box()

with X = seq(0, duration, length = n_frames) and Y = seq(0, 2, length = 65), i.e. a
corner-aligned point grid filling the plot region exactly (xaxs = yaxs = "i").

Only two things are measured from the shipped JPEGs rather than taken from the source: the
plot box in pixels (R's default margins at 50 dpi) and the anti-aliased frame colour, plus
the JPEG quantisation tables of the Quartz encoder. `scripts/vu2024_fusion/validate_renderer.py`
does that and then validates the whole thing by scoring re-rendered images with the trained
CNN against the shipped ones.
"""

from __future__ import annotations

import colorsys
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter

PALETTE_PATH = Path(__file__).with_name("seewave_palette.json")
IMAGE_SIZE = 480
UNDRAWN_DB = -1000.0  # sentinel far below any floor so blank cells stay blank after interpolation


def spectro_colors(n: int = 30) -> np.ndarray:
    """seewave::spectro.colors(n) as a [n, 3] uint8 array, lowest level first."""
    j = k = n // 3
    i = n - j - k
    colours = []
    for h, s in zip(np.linspace(31 / 60, 43 / 60, i), np.linspace(0.0, 1.0, i)):
        colours.append(colorsys.hsv_to_rgb(h, s, 1.0))
    for h, v in zip(np.linspace(21 / 60, 9 / 60, j), np.linspace(0.5, 0.8, j)):
        colours.append(colorsys.hsv_to_rgb(h, 1.0, v))
    for h, s in zip(np.linspace(8 / 60, 1 / 60, k), np.linspace(0.5, 1.0, k)):
        colours.append(colorsys.hsv_to_rgb(h, s, 1.0))
    return (np.array(colours) * 255).round().astype(np.uint8)


@dataclass
class RenderConfig:
    wl: int = 512
    flim_hz: tuple[float, float] = (0.0, 2000.0)
    n_levels: int = 30               # seq(maxz - 30, maxz, by = 1)
    interpolation: str = "nearest"   # "nearest" (image()-like cells) or "bilinear" (filled.contour-like)
    # Measured from the shipped JPEGs (R defaults at 50 dpi): plot interior and frame.
    box: tuple[int, int, int, int] = (41, 429, 41, 459)   # fill region: top, bottom, left, right (exclusive)
    frame_box: tuple[int, int, int, int] = (40, 430, 40, 460)   # outer edge of the box() line, drawn on top of the fill
    frame_width: int = 2
    frame_colour: tuple[int, int, int] = (188, 188, 188)   # 1 px black box(), anti-aliased over 2 px
    background: tuple[int, int, int] = (255, 255, 255)
    jpeg_qtables: list | None = field(default=None, repr=False)  # shipped images' tables (Quartz encoder)
    jpeg_subsampling: str = "4:2:0"
    blur_sigma: float = 0.0          # Quartz anti-aliases polygon edges; a sub-pixel blur mimics it
    lut: np.ndarray | None = field(default=None, repr=False)     # defaults to spectro_colors(n_levels)

    def palette(self) -> np.ndarray:
        return self.lut if self.lut is not None else spectro_colors(self.n_levels)


def load_palette(path: Path = PALETTE_PATH) -> RenderConfig:
    data = json.loads(Path(path).read_text())
    cfg = RenderConfig(
        wl=int(data.get("wl", 512)),
        flim_hz=tuple(float(v) for v in data.get("flim_hz", (0.0, 2000.0))),
        n_levels=int(data.get("n_levels", 30)),
        interpolation=str(data.get("interpolation", "nearest")),
        box=tuple(int(v) for v in data["box"]),
        frame_box=tuple(int(v) for v in data.get("frame_box", (40, 430, 40, 460))),
        frame_width=int(data.get("frame_width", 2)),
        frame_colour=tuple(int(v) for v in data.get("frame_colour", (188, 188, 188))),
        background=tuple(int(v) for v in data.get("background", (255, 255, 255))),
        jpeg_qtables=data.get("jpeg_qtables"),
        jpeg_subsampling=str(data.get("jpeg_subsampling", "4:2:0")),
        blur_sigma=float(data.get("blur_sigma", 0.0)),
    )
    if data.get("lut") is not None:
        cfg.lut = np.asarray(data["lut"], dtype=np.uint8)
    return cfg


def save_palette(cfg: RenderConfig, path: Path = PALETTE_PATH) -> None:
    payload = {
        "wl": cfg.wl,
        "flim_hz": list(cfg.flim_hz),
        "n_levels": cfg.n_levels,
        "interpolation": cfg.interpolation,
        "box": list(cfg.box),
        "frame_box": list(cfg.frame_box),
        "frame_width": cfg.frame_width,
        "frame_colour": list(cfg.frame_colour),
        "background": list(cfg.background),
        "jpeg_qtables": cfg.jpeg_qtables,
        "jpeg_subsampling": cfg.jpeg_subsampling,
        "blur_sigma": cfg.blur_sigma,
        "lut": None if cfg.lut is None else cfg.lut.tolist(),
    }
    Path(path).write_text(json.dumps(payload, indent=1))


def stft_magnitude(y: np.ndarray, wl: int = 512) -> np.ndarray:
    """seewave stdft with ovlp = 0, zp = 0, scale = TRUE: Hanning frames starting at
    0, wl, 2wl, ... while start + wl <= n; magnitude of bins 0 .. wl/2 - 1; divided by the
    global maximum. Returns [wl/2, n_frames]."""
    y = np.asarray(y, dtype=np.float64)
    n_frames = (len(y) - wl) // wl + 1
    if n_frames < 1:
        y = np.pad(y, (0, wl - len(y)))
        n_frames = 1
    idx = np.arange(wl)[None, :] + wl * np.arange(n_frames)[:, None]
    window = np.hanning(wl)  # seewave hanning.w: 0.5 - 0.5 cos(2 pi k / (n - 1)), symmetric
    spectrum = 2.0 * np.abs(np.fft.rfft(y[idx] * window, n=wl, axis=1))[:, : wl // 2] / wl
    peak = spectrum.max()
    if peak > 0:
        spectrum = spectrum / peak
    return spectrum.T


def spectro_db(y: np.ndarray, sr: int, cfg: RenderConfig) -> tuple[np.ndarray, np.ndarray]:
    """dB matrix [65, n_frames] exactly as seewave computes it before plotting, plus bin
    frequencies. Cells equal to their row median give -inf (log of 0) and stay unfilled."""
    mag = stft_magnitude(y, cfg.wl)
    mag = np.abs(mag - np.median(mag, axis=1, keepdims=True))   # noisereduction = 1, on all bins
    n_bins = mag.shape[0]
    fl1 = int(cfg.flim_hz[0] / 1000.0 * n_bins * 2000.0 / sr)
    fl2 = int(cfg.flim_hz[1] / 1000.0 * n_bins * 2000.0 / sr)
    mag = mag[fl1 : fl2 + 1]
    freqs = np.arange(fl1, fl2 + 1) * sr / cfg.wl
    with np.errstate(divide="ignore"):
        db = 20.0 * np.log10(mag)
    return db, freqs


def level_bounds(db: np.ndarray, cfg: RenderConfig) -> tuple[float, float]:
    """(floor, ceiling) of collevels: ceiling = round(max(z)), floor = ceiling - n_levels.

    A clip with a single STFT frame (or digital silence) has every cell equal to its row
    median, so `abs(z - noise)` is all zero and nothing is finite; it renders blank."""
    finite = db[np.isfinite(db)]
    ceiling = float(np.round(finite.max())) if finite.size else 0.0
    return ceiling - cfg.n_levels, ceiling


def db_to_levels(db: np.ndarray, cfg: RenderConfig, bounds: tuple[float, float]) -> np.ndarray:
    """Colour band index per cell (0 .. n_levels-1), -1 where filled.contour leaves the cell
    unfilled (below the lowest level or above the highest)."""
    floor, ceiling = bounds
    idx = np.floor(np.nan_to_num(db, nan=floor - 1, neginf=floor - 1) - floor).astype(int)
    idx[(db < floor) | (db > ceiling)] = -1
    idx[idx >= cfg.n_levels] = cfg.n_levels - 1  # a value exactly at the ceiling is in the top band
    return idx


def upsample_db(db: np.ndarray, cfg: RenderConfig) -> np.ndarray:
    """Map the [F, T] dB grid onto the plot box (H, W), row 0 of the result at the top.

    Grid point i sits at x = i / (T - 1) across the box (xaxs = "i"), likewise for frequency.
    "nearest" gives each pixel the value of its nearest grid point (R image()-like cells);
    "bilinear" is corner-aligned interpolation, closer to what .filled.contour draws."""
    top, bottom, left, right = cfg.box
    height, width = bottom - top, right - left
    n_freq, n_time = db.shape
    filled = np.nan_to_num(db, nan=UNDRAWN_DB, neginf=UNDRAWN_DB).astype(np.float32)
    if cfg.interpolation == "nearest":
        cols = np.round(np.arange(width) / max(width - 1, 1) * (n_time - 1)).astype(int)
        rows = np.round(np.arange(height) / max(height - 1, 1) * (n_freq - 1)).astype(int)
        out = filled[rows[:, None], cols[None, :]]
    else:
        field_ = torch.from_numpy(filled)[None, None]
        out = F.interpolate(field_, size=(height, width), mode="bilinear", align_corners=True)[0, 0].numpy()
    return out[::-1]


def db_to_image(db: np.ndarray, cfg: RenderConfig) -> Image.Image:
    """Paint the dB grid into a white 480x480 canvas the way seewave's plot comes out."""
    top, bottom, left, right = cfg.box
    bounds = level_bounds(db, cfg)
    field_ = upsample_db(db, cfg)
    levels = db_to_levels(np.where(field_ <= UNDRAWN_DB / 2, -np.inf, field_), cfg, bounds)
    lut = cfg.palette()
    rgb = np.empty(levels.shape + (3,), dtype=np.uint8)
    rgb[:] = cfg.background
    drawn = levels >= 0
    rgb[drawn] = lut[levels[drawn]]
    tile = Image.fromarray(rgb, mode="RGB")
    if cfg.blur_sigma > 0:
        tile = tile.filter(ImageFilter.GaussianBlur(cfg.blur_sigma))
    canvas = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), cfg.background)
    canvas.paste(tile, (left, top))
    if cfg.frame_width > 0:
        ft, fb, fl, fr = cfg.frame_box
        ImageDraw.Draw(canvas).rectangle((fl, ft, fr - 1, fb - 1), outline=tuple(cfg.frame_colour), width=cfg.frame_width)
    return canvas


def save_jpeg(image: Image.Image, out_path: str | Path, cfg: RenderConfig, quality: int = 92) -> None:
    """Encode like the shipped files: their own quantisation tables when known, else `quality`."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    if cfg.jpeg_qtables:
        image.save(out_path, format="JPEG", qtables=cfg.jpeg_qtables, subsampling=cfg.jpeg_subsampling)
    else:
        image.save(out_path, format="JPEG", quality=quality, subsampling=cfg.jpeg_subsampling)


def render(y: np.ndarray, sr: int, cfg: RenderConfig, out_path: str | Path | None = None, quality: int = 92) -> Image.Image:
    db, _ = spectro_db(y, sr, cfg)
    image = db_to_image(db, cfg)
    if out_path is not None:
        save_jpeg(image, out_path, cfg, quality)
    return image


def grid_points(n_freq: int, n_time: int, cfg: RenderConfig) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates of the grid points: x per frame [n_time], y per bin [n_freq]
    (bin 0 at the bottom edge of the box, the last bin at the top edge)."""
    top, bottom, left, right = cfg.box
    x = np.round(np.linspace(left, right - 1, n_time)).astype(int)
    y = np.round(np.linspace(bottom - 1, top, n_freq)).astype(int)
    return x, y
