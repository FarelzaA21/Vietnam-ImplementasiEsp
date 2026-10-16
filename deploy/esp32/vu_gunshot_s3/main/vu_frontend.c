// Same order of operations as MelSpecFrontend.__call__ + quantize_int8:
// s16 / 32768 -> * hann -> zero-pad to N_FFT -> rfft -> re^2 + im^2 -> filterbank -> logf(+offset)
// -> (x - mean) / std -> roundf(x / scale) + zero_point, clamped to int8.
// The rfft is a N_FFT/2-point complex radix-2 FFT of the even/odd samples plus the usual split
// step, which halves the float work per frame.
#include "vu_frontend.h"

#include <math.h>
#include <string.h>

_Static_assert((VU_FFT_HALF & (VU_FFT_HALF - 1)) == 0, "N_FFT must be a power of two");
_Static_assert(VU_TINY_WIN_LENGTH <= VU_TINY_N_FFT, "window longer than the FFT");
_Static_assert(VU_TINY_HOP_LENGTH <= VU_TINY_WIN_LENGTH, "hop longer than the window");
_Static_assert(VU_TINY_N_BINS == VU_FFT_HALF + 1, "bin count does not match N_FFT");

static const double kPi = 3.14159265358979323846;

void vu_frontend_init(vu_frontend_t *fe)
{
    for (int j = 0; j < VU_FFT_HALF / 2; ++j) {
        double angle = -2.0 * kPi * j / VU_FFT_HALF;
        fe->fft_twiddle[j].re = (float)cos(angle);
        fe->fft_twiddle[j].im = (float)sin(angle);
    }
    for (int k = 0; k <= VU_FFT_HALF; ++k) {
        double angle = -2.0 * kPi * k / VU_TINY_N_FFT;
        fe->split_twiddle[k].re = (float)cos(angle);
        fe->split_twiddle[k].im = (float)sin(angle);
    }
    for (int m = 0; m < VU_TINY_N_MELS; ++m) {
        const float *row = &g_vu_tiny_mel_fb[m * VU_TINY_N_BINS];
        int first = 0, last = -1;
        while (first < VU_TINY_N_BINS && row[first] == 0.0f) {
            ++first;
        }
        for (int b = VU_TINY_N_BINS - 1; b >= first; --b) {
            if (row[b] != 0.0f) {
                last = b;
                break;
            }
        }
        fe->mel_first[m] = (int16_t)(first < VU_TINY_N_BINS ? first : 0);
        fe->mel_count[m] = (int16_t)(last >= first ? last - first + 1 : 0);
    }
    vu_frontend_reset(fe);
}

void vu_frontend_reset(vu_frontend_t *fe)
{
    memset(fe->history, 0, sizeof(fe->history));
    fe->filled = 0;
}

static void fft_in_place(vu_frontend_t *fe)
{
    vu_complex_t *a = fe->work;
    for (int i = 1, j = 0; i < VU_FFT_HALF; ++i) {
        int bit = VU_FFT_HALF >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            vu_complex_t t = a[i];
            a[i] = a[j];
            a[j] = t;
        }
    }
    for (int len = 2; len <= VU_FFT_HALF; len <<= 1) {
        int half = len >> 1;
        int stride = VU_FFT_HALF / len;
        for (int start = 0; start < VU_FFT_HALF; start += len) {
            for (int j = 0; j < half; ++j) {
                vu_complex_t w = fe->fft_twiddle[j * stride];
                vu_complex_t u = a[start + j];
                vu_complex_t v = a[start + j + half];
                float vr = v.re * w.re - v.im * w.im;
                float vi = v.re * w.im + v.im * w.re;
                a[start + j].re = u.re + vr;
                a[start + j].im = u.im + vi;
                a[start + j + half].re = u.re - vr;
                a[start + j + half].im = u.im - vi;
            }
        }
    }
}

static void power_spectrum(vu_frontend_t *fe)
{
    for (int n = 0; n < VU_FFT_HALF; ++n) {
        int i0 = 2 * n, i1 = 2 * n + 1;
        float x0 = i0 < VU_TINY_WIN_LENGTH ? (fe->history[i0] / 32768.0f) * g_vu_tiny_hann[i0] : 0.0f;
        float x1 = i1 < VU_TINY_WIN_LENGTH ? (fe->history[i1] / 32768.0f) * g_vu_tiny_hann[i1] : 0.0f;
        fe->work[n].re = x0;
        fe->work[n].im = x1;
    }
    fft_in_place(fe);

    // X[k] = E[k] + W^k O[k], E = (Z[k] + conj Z[M-k]) / 2, O = -i (Z[k] - conj Z[M-k]) / 2.
    for (int k = 0; k <= VU_FFT_HALF; ++k) {
        vu_complex_t z = fe->work[k % VU_FFT_HALF];
        vu_complex_t zc = fe->work[(VU_FFT_HALF - k) % VU_FFT_HALF];
        float er = 0.5f * (z.re + zc.re);
        float ei = 0.5f * (z.im - zc.im);
        float or_ = 0.5f * (z.im + zc.im);
        float oi = -0.5f * (z.re - zc.re);
        vu_complex_t w = fe->split_twiddle[k];
        float xr = er + (or_ * w.re - oi * w.im);
        float xi = ei + (or_ * w.im + oi * w.re);
        fe->power[k] = xr * xr + xi * xi;
    }
}

bool vu_frontend_push(vu_frontend_t *fe, const int16_t *hop, int8_t *frame_out)
{
    const int keep = VU_TINY_WIN_LENGTH - VU_TINY_HOP_LENGTH;
    memmove(fe->history, fe->history + VU_TINY_HOP_LENGTH, keep * sizeof(int16_t));
    memcpy(fe->history + keep, hop, VU_TINY_HOP_LENGTH * sizeof(int16_t));
    fe->filled += VU_TINY_HOP_LENGTH;
    if (fe->filled < VU_TINY_WIN_LENGTH) {
        return false;
    }
    fe->filled = VU_TINY_WIN_LENGTH;

    power_spectrum(fe);
    for (int m = 0; m < VU_TINY_N_MELS; ++m) {
        const float *row = &g_vu_tiny_mel_fb[m * VU_TINY_N_BINS];
        float mel = 0.0f;
        for (int b = fe->mel_first[m], end = b + fe->mel_count[m]; b < end; ++b) {
            mel += row[b] * fe->power[b];
        }
        float feature = (logf(mel + VU_TINY_LOG_OFFSET) - VU_TINY_NORM_MEAN) / VU_TINY_NORM_STD;
        float q = roundf(feature / VU_TINY_INPUT_SCALE) + VU_TINY_INPUT_ZERO_POINT;
        frame_out[m] = (int8_t)(q < -128.0f ? -128 : (q > 127.0f ? 127 : q));
    }
    return true;
}
