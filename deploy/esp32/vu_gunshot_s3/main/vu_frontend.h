// Streaming log-mel frontend of the Vu student, mirroring src/data/components/melspec_frontend.py.
// Plain C (no ESP-IDF) so the same file also builds on the host for the Python parity check
// (scripts/vu2024_esp/make_golden.py).
#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#include "vu_tiny_frontend.h"

#define VU_FFT_HALF (VU_TINY_N_FFT / 2)

typedef struct {
    float re;
    float im;
} vu_complex_t;

typedef struct {
    int16_t history[VU_TINY_WIN_LENGTH];  // last WIN_LENGTH samples, oldest first
    int filled;                           // samples seen since reset, saturating at WIN_LENGTH
    vu_complex_t fft_twiddle[VU_FFT_HALF / 2];
    vu_complex_t split_twiddle[VU_FFT_HALF + 1];
    vu_complex_t work[VU_FFT_HALF];
    float power[VU_TINY_N_BINS];
    int16_t mel_first[VU_TINY_N_MELS];  // first non-zero filterbank bin per band
    int16_t mel_count[VU_TINY_N_MELS];  // number of bins from mel_first that can be non-zero
} vu_frontend_t;

// Builds the twiddle and sparse filterbank tables, then resets the history.
void vu_frontend_init(vu_frontend_t *fe);

// Forgets the audio history (the next frame comes after WIN_LENGTH new samples).
void vu_frontend_reset(vu_frontend_t *fe);

// Feeds exactly VU_TINY_HOP_LENGTH new samples. Once WIN_LENGTH samples have been seen, writes
// the int8 feature frame (VU_TINY_N_MELS values, quantised for the model input) of the last
// WIN_LENGTH samples and returns true.
bool vu_frontend_push(vu_frontend_t *fe, const int16_t *hop, int8_t *frame_out);

#ifdef __cplusplus
}
#endif
