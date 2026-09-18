"""Acoustic descriptors aimed at separating gunshots from impulsive confusers.

This module exposes a compact feature extractor that turns a waveform into a
fixed-length descriptor vector suitable for classical ML and simple MLP models.
"""

from __future__ import annotations

import numpy as np
import librosa
from scipy import signal, stats

SR = 44100
ENV_HOP = 64
ENV_HOP_FINE = 16
EVT_PRE, EVT_POST = 0.020, 0.480
EPS = 1e-12

BANDS = [(20, 200), (200, 1000), (1000, 4000), (4000, 11000), (11000, 20000)]
BAND_NAMES = ["b20_200", "b200_1k", "b1k_4k", "b4k_11k", "b11k_20k"]
TBANDS = [(100, 500), (500, 2000), (2000, 6000), (6000, 16000)]
TBAND_NAMES = ["lo", "mlo", "mhi", "hi"]


def envelope(y, hop=ENV_HOP):
    """RMS envelope, dB, peak-referenced."""
    e = librosa.feature.rms(y=y, frame_length=4 * hop, hop_length=hop, center=True)[0]
    return e


def db(x):
    return 20.0 * np.log10(np.maximum(x, EPS))


def _attack_decay(env, sr, hop):
    if env.size < 4:
        return dict.fromkeys(["attack_ms", "attack_slope", "t20_ms", "t40_ms", "decay_r2"], np.nan)
    p = int(np.argmax(env))
    pk = env[p]
    out = {}

    pre = env[: p + 1]
    if pre.size >= 2 and pk > 0:
        i10 = np.where(pre <= 0.10 * pk)[0]
        i90 = np.where(pre <= 0.90 * pk)[0]
        a = i10[-1] if i10.size else 0
        b = i90[-1] if i90.size else p
        t = max((b - a) * hop / sr * 1000.0, hop / sr * 1000.0)
        out["attack_ms"] = t
        out["attack_slope"] = (db(pk * 0.9) - db(pk * 0.1)) / t
    else:
        out["attack_ms"] = out["attack_slope"] = np.nan

    post = db(env[p:]) - db(pk)
    for tag, thr in (("t20_ms", -20.0), ("t40_ms", -40.0)):
        k = np.where(post <= thr)[0]
        out[tag] = (k[0] * hop / sr * 1000.0) if k.size else np.nan

    k = np.where(post <= -30.0)[0]
    end = k[0] if k.size else post.size
    seg = post[:end]
    if seg.size >= 8:
        x = np.arange(seg.size)
        sl, ic = np.polyfit(x, seg, 1)
        res = seg - (sl * x + ic)
        out["decay_r2"] = 1.0 - res.var() / max(seg.var(), EPS)
    else:
        out["decay_r2"] = np.nan
    return out


def _band_filter(y, sr, lo, hi):
    hi = min(hi, sr / 2 * 0.98)
    if lo >= hi:
        return np.zeros_like(y)
    sos = signal.butter(4, [lo, hi], btype="band", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, y).astype(np.float32)


def _spec_moments(freqs, p):
    p = p / max(p.sum(), EPS)
    c = float((freqs * p).sum())
    v = float((((freqs - c) ** 2) * p).sum())
    s = np.sqrt(max(v, EPS))
    sk = float((((freqs - c) / s) ** 3 * p).sum())
    ku = float((((freqs - c) / s) ** 4 * p).sum())
    return c, s, sk, ku


def extract(y, sr=SR):
    """Compute a fixed-length acoustic descriptor vector for a waveform."""
    f = {}
    y = np.asarray(y, dtype=np.float32)
    if y.size < int(0.05 * sr):
        y = np.pad(y, (0, int(0.05 * sr) - y.size))
    y = y - y.mean()
    m = np.abs(y).max()
    if m < EPS:
        return None
    y = y / m

    env = envelope(y)
    tenv = np.arange(env.size) * ENV_HOP / sr

    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=256)
    try:
        on = librosa.onset.onset_detect(
            onset_envelope=oenv,
            sr=sr,
            hop_length=256,
            backtrack=True,
            delta=0.30,
            wait=3,
        )
    except librosa.util.exceptions.ParameterError:
        # backtrack=True raises "Attempting to match empty event list" when no onset clears
        # delta (near-silent or very short clips); that is simply zero onsets.
        on = np.array([], dtype=int)
    dur = y.size / sr
    ot = on * 256 / sr
    f["n_onsets"] = float(len(on))
    f["onset_rate_hz"] = len(on) / dur
    if len(ot) >= 3:
        ioi = np.diff(ot)
        f["ioi_mean_ms"] = float(ioi.mean() * 1000)
        f["ioi_cv"] = float(ioi.std() / max(ioi.mean(), EPS))
        f["ioi_min_ms"] = float(ioi.min() * 1000)
    else:
        f["ioi_mean_ms"] = f["ioi_cv"] = f["ioi_min_ms"] = np.nan
    if len(ot) >= 2:
        amps = np.array(
            [
                env[min(int(t * sr / ENV_HOP), env.size - 1) : min(int((t + 0.05) * sr / ENV_HOP) + 1, env.size)].max()
                for t in ot
            ]
        )
        f["evt_amp_cv"] = float(amps.std() / max(amps.mean(), EPS))
        f["max_onsets_per_s"] = float(max((np.abs(ot - t) < 0.5).sum() for t in ot))
    else:
        f["evt_amp_cv"] = np.nan
        f["max_onsets_per_s"] = float(len(ot))

    e2 = env ** 2
    ordered = np.sort(e2)
    cumulative = ordered.cumsum() / max(e2.sum(), EPS)
    if cumulative.size > 0:
        f["energy_gini"] = float(1.0 - 2.0 * np.trapezoid(cumulative, dx=1.0 / env.size))
    else:
        f["energy_gini"] = 0.0
    f["clip_crest_db"] = float(db(np.abs(y).max()) - db(np.sqrt((y ** 2).mean())))

    p_env = int(np.argmax(env))
    peak_t = tenv[p_env]
    s0 = max(int((peak_t - EVT_PRE) * sr), 0)
    s1 = min(int((peak_t + EVT_POST) * sr), y.size)
    ev = y[s0:s1]
    if ev.size < int(0.05 * sr):
        ev = np.pad(ev, (0, int(0.05 * sr) - ev.size))
    f["evt_pos_frac"] = float(peak_t / dur)

    eenv = envelope(ev, ENV_HOP_FINE)
    f.update(_attack_decay(eenv, sr, ENV_HOP_FINE))

    ep = eenv / max(eenv.max(), EPS)
    f["eff_dur_ms"] = float((ep > 10 ** (-20 / 20)).sum() * ENV_HOP_FINE / sr * 1000)
    f["temporal_centroid_ms"] = float((np.arange(ep.size) * ep).sum() / max(ep.sum(), EPS) * ENV_HOP_FINE / sr * 1000)
    f["env_kurtosis"] = float(stats.kurtosis(eenv))
    f["env_skew"] = float(stats.skew(eenv))
    f["wave_kurtosis"] = float(stats.kurtosis(ev))
    f["evt_crest_db"] = float(db(np.abs(ev).max()) - db(np.sqrt((ev ** 2).mean() + EPS)))
    f["zcr"] = float(librosa.feature.zero_crossing_rate(ev, frame_length=1024, hop_length=256).mean())

    blast = ev[int(0.010 * sr) : int(0.130 * sr)]
    nfft = 4096
    fr, P = signal.welch(blast, fs=sr, nperseg=min(1024, blast.size), nfft=nfft, scaling="spectrum")
    P = np.maximum(P, EPS)
    c, sp, sk, ku = _spec_moments(fr, P)
    f["spec_centroid_hz"], f["spec_spread_hz"] = c, sp
    f["spec_skew"], f["spec_kurt"] = sk, ku
    cs = P.cumsum() / P.sum()
    f["rolloff85_hz"] = float(fr[np.searchsorted(cs, 0.85)])
    f["rolloff95_hz"] = float(fr[np.searchsorted(cs, 0.95)])
    f["spec_flatness_db"] = float(10 * np.log10(np.exp(np.log(P).mean()) / P.mean()))
    pn = P / P.sum()
    f["spec_entropy"] = float(-(pn * np.log2(pn + EPS)).sum() / np.log2(pn.size))
    f["spec_crest_db"] = float(10 * np.log10(P.max() / P.mean()))

    sel = (fr >= 300) & (fr <= 16000)
    if sel.sum() > 10:
        f["spec_slope_db_oct"] = float(np.polyfit(np.log2(fr[sel]), 10 * np.log10(P[sel]), 1)[0])
    else:
        f["spec_slope_db_oct"] = np.nan

    tot = P.sum()
    for (lo, hi), nm in zip(BANDS, BAND_NAMES):
        f[f"E_{nm}"] = float(10 * np.log10(P[(fr >= lo) & (fr < hi)].sum() / tot + EPS))
    f["hf_lf_ratio_db"] = f["E_b4k_11k"] - f["E_b20_200"]
    f["vhf_frac_db"] = f["E_b11k_20k"]

    S = np.abs(librosa.stft(ev, n_fft=2048, hop_length=256)) ** 2
    f["spec_contrast_mean"] = float(librosa.feature.spectral_contrast(S=np.sqrt(S), sr=sr, n_bands=6).mean())
    yh, yp = librosa.effects.hpss(ev, margin=2.0)
    f["percussive_frac"] = float((yp ** 2).sum() / max((yp ** 2).sum() + (yh ** 2).sum(), EPS))
    f["spec_flux_onset"] = float(np.diff(np.sqrt(S).sum(0)).max() / max(np.sqrt(S).sum(0).max(), EPS))

    mf = librosa.feature.mfcc(y=ev, sr=sr, n_mfcc=13, n_fft=2048, hop_length=256)
    for i in range(13):
        f[f"mfcc{i + 1}"] = float(mf[i].mean())

    tpk, t20 = {}, {}
    for (lo, hi), nm in zip(TBANDS, TBAND_NAMES):
        yb = _band_filter(ev, sr, lo, hi)
        eb = envelope(yb, ENV_HOP_FINE)
        if eb.max() < EPS:
            tpk[nm], t20[nm] = np.nan, np.nan
            continue
        ad = _attack_decay(eb, sr, ENV_HOP_FINE)
        tpk[nm] = float(np.argmax(eb)) * ENV_HOP_FINE / sr * 1000
        t20[nm] = ad["t20_ms"]
        f[f"t20_{nm}_ms"] = ad["t20_ms"]
        f[f"attack_{nm}_ms"] = ad["attack_ms"]
    f["t20_ratio_hi_lo"] = float(np.log10((t20["hi"] + 1) / (t20["lo"] + 1))) if np.isfinite(t20["hi"]) and np.isfinite(t20["lo"]) else np.nan
    f["onset_disp_hi_lo_ms"] = float(tpk["hi"] - tpk["lo"]) if np.isfinite(tpk["hi"]) and np.isfinite(tpk["lo"]) else np.nan
    f["onset_disp_mhi_mlo_ms"] = float(tpk["mhi"] - tpk["mlo"]) if np.isfinite(tpk["mhi"]) and np.isfinite(tpk["mlo"]) else np.nan

    e_ac = env - env.mean()
    fs_env = sr / ENV_HOP
    if e_ac.size > 64:
        fm, Pm = signal.welch(e_ac, fs=fs_env, nperseg=min(512, e_ac.size))
        Pm = np.maximum(Pm, EPS)
        sel = (fm >= 1) & (fm <= 200)
        fm, Pm = fm[sel], Pm[sel]
        if Pm.size:
            tt = Pm.sum()
            f["mod_peak_hz"] = float(fm[np.argmax(Pm)])
            for lo, hi, nm in ((1, 4, "m1_4"), (4, 12, "m4_12"), (12, 40, "m12_40"), (40, 200, "m40_200")):
                f[f"mod_{nm}"] = float(Pm[(fm >= lo) & (fm < hi)].sum() / tt)
            f["mod_depth"] = float(env.std() / max(env.mean(), EPS))

    if not f:
        return None
    return f


FEATURE_ORDER = [
    "n_onsets", "onset_rate_hz", "ioi_mean_ms", "ioi_cv", "ioi_min_ms", "evt_amp_cv", "max_onsets_per_s",
    "energy_gini", "clip_crest_db", "evt_pos_frac", "attack_ms", "attack_slope", "t20_ms", "t40_ms",
    "decay_r2", "eff_dur_ms", "temporal_centroid_ms", "env_kurtosis", "env_skew", "wave_kurtosis",
    "evt_crest_db", "zcr", "spec_centroid_hz", "spec_spread_hz", "spec_skew", "spec_kurt", "rolloff85_hz",
    "rolloff95_hz", "spec_flatness_db", "spec_entropy", "spec_crest_db", "spec_slope_db_oct", "E_b20_200",
    "E_b200_1k", "E_b1k_4k", "E_b4k_11k", "E_b11k_20k", "hf_lf_ratio_db", "vhf_frac_db",
    "spec_contrast_mean", "percussive_frac", "spec_flux_onset", "mfcc1", "mfcc2", "mfcc3", "mfcc4",
    "mfcc5", "mfcc6", "mfcc7", "mfcc8", "mfcc9", "mfcc10", "mfcc11", "mfcc12", "mfcc13",
    "t20_lo_ms", "attack_lo_ms", "t20_mlo_ms", "attack_mlo_ms", "t20_mhi_ms", "attack_mhi_ms",
    "t20_hi_ms", "attack_hi_ms", "t20_ratio_hi_lo", "onset_disp_hi_lo_ms", "onset_disp_mhi_mlo_ms",
    "mod_peak_hz", "mod_m1_4", "mod_m4_12", "mod_m12_40", "mod_m40_200", "mod_depth",
]


# Descriptors that are *undefined* for a clip rather than zero: a decay time that never
# reaches its threshold inside the event window is reported as the window length, so it
# stays monotone with real decay times. Everything else (inter-onset stats with a single
# event, ratios/moments on zero variance, modulation on a too-short envelope) falls to 0.0;
# `n_onsets` already carries the "only one event" information.
EVT_WINDOW_MS = (EVT_PRE + EVT_POST) * 1000.0
FEATURE_FILL = {
    key: EVT_WINDOW_MS
    for key in ("t20_ms", "t40_ms", "t20_lo_ms", "t20_mlo_ms", "t20_mhi_ms", "t20_hi_ms")
}


def compute_feature_vector(y, sr=SR):
    """Fixed-length, always-finite descriptor vector in `FEATURE_ORDER`.

    `extract` keeps NaN / missing keys to mean "undefined" for analysis; this is the one
    place where those are resolved to model-safe values (see `FEATURE_FILL`). A silent clip
    yields the zero vector.
    """
    feats = extract(y, sr=sr)
    if feats is None:
        return np.zeros(len(FEATURE_ORDER), dtype=np.float32)
    out = np.empty(len(FEATURE_ORDER), dtype=np.float32)
    for i, key in enumerate(FEATURE_ORDER):
        value = feats.get(key)
        if value is None or not np.isfinite(value):
            value = FEATURE_FILL.get(key, 0.0)
        out[i] = float(value)
    # posinf/neginf -> 0.0 deliberately: the float32-max default would wreck standardisation.
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
