# Vu gunshot detector on ESP32 (esp-tflite-micro)

An ESP32-sized student of the Vu et al. (2024) AlexNet. It makes one gunshot/noise
decision per 6 s, 16 kHz window, like the paper model. It reads a log-mel patch
computed on the device instead of a seewave JPEG.

|                         | AlexNet (paper, `vu2024_repro`) | Student (`vu_tiny_model/`) |
|-------------------------|---------------------------------|----------------------------|
| Parameters              | 7.32 M                          | 10.6 k                     |
| Weights (int8)          | ~7.3 MB                         | `.tflite` 28.2 KB          |
| MACs per 6 s window     | 660 M                           | 4.8 M                      |
| Peak activations (int8) | ~344 KB (conv1 in + out)        | ~150 KB (estimate)         |
| Input                   | 224x224 RGB JPEG (seewave, R)   | 374 x 32 log-mel, int8     |

## Accuracy: read this before deploying

Measured with `scripts/vu2024_esp/evaluate.py`. The threshold is picked on `valid` and
applied unchanged to the test splits. `test_windows` is the paper's two 1-h recordings.
It is the only split that shares no source recording with training, and it has only
**4 gunshots** (2389 noise windows).

| Model                        | test_windows AUC | AP   | Hits at threshold | False windows at threshold |
|------------------------------|------------------|------|-------------------|----------------------------|
| AlexNet teacher              | 1.000            | 0.85 | 4/4               | 163                        |
| Student fp32, 3 seeds, a=0   | 0.83-1.00        | 0.26-0.44 | 3/4          | 26-43                      |
| Student fp32, 3 seeds, a=0.5 | 0.90-0.99        | 0.31-0.39 | 3-4/4        | 70-485                     |
| **Exported int8** (a=0, seed 3) | 0.833         | 0.44 | 3/4               | 170                        |

- The student ranks the held-out gunshots **worse than the AlexNet** (AP about 0.4 against 0.85).
  With 4 positives every number here has a very wide interval.
- `valid` and `test_clips` share source recordings with `train`. Both are saturated (AUC around 1.0)
  and cannot tell models apart. The exported run was chosen by lowest validation loss among
  the a=0 seeds, which all reach F1 1.0 on `valid`. It was not chosen on test scores.
- The threshold transfers poorly. The fp32 and int8 versions of the same model get thresholds
  0.7 logit apart from `valid`, and that moves the false windows from 35 to 170.
- int8 matches fp32 (AUC change 0.002 or less on every split).

## Files (generated; do not edit)

- `vu_tiny_model/vu_tiny_model_data.{h,cc}`: the int8 TFLite flatbuffer (`g_vu_tiny_model`).
- `vu_tiny_model/vu_tiny_frontend.{h,c}`: frontend constants, the Hann window and the
  32 x 257 mel filterbank. Also the input/output quantisation and the threshold.

## Firmware integration (ESP-IDF)

**Ready to flash:** [`vu_gunshot_s3/`](vu_gunshot_s3/README.md) is an ESP-IDF project for the
ESP32-S3 that does all of the steps below, with a prebuilt image that needs only `esptool`.
It runs a golden-clip self-test at boot, then live detection from an INMP441. The steps are
kept here for porting to another firmware.

1. Add `espressif/esp-tflite-micro` with `idf.py add-dependency "espressif/esp-tflite-micro"`.
   Copy `vu_tiny_model/` into your component.
2. Op resolver: `MicroMutableOpResolver<7>` with `AddConv2D`, `AddDepthwiseConv2D`,
   `AddFullyConnected`, `AddMean`, `AddPad`, `AddReduceMax`, `AddReshape`.
3. Arena: start at 240 KB in internal RAM on the S3 (esp-tflite-micro with the ESP-NN kernels
   asks for 233,936 B; the host figure of ~157 KB is too small). After `AllocateTensors()`, call
   `interpreter.arena_used_bytes()` and trim to that number plus a margin.
4. **Stream the frontend; do not buffer audio.** 6 s of s16 audio is 192 KB, and that
   plus the arena would not fit the ESP32-S2's 320 KB SRAM. Read the I2S mic (e.g. INMP441)
   at 16 kHz mono. Every 256 new samples, build one frame:
   - take the last 512 samples;
   - multiply by the Hann window;
   - rfft(512), then power `re^2 + im^2`;
   - multiply by the mel filterbank;
   - apply `logf`, normalise, then quantise to int8.

   Push the frame into a 374 x 32 int8 ring buffer (12 KB). The model input is the ring
   unrolled oldest-first, laid out `[frame][mel]`.
5. Run the model every N frames (for example every 1-2 s). Dequantise the output and fire when
   `logit >= VU_TINY_THRESHOLD_LOGIT`.

**ESP32-S2 has no FPU.** The float frontend uses soft-float, and one 512-point FFT
every 16 ms is the largest cost. If it is too slow, move it to fixed point
(`dsps_fft2r_sc16` in esp-dsp, integer log). Then check the int8 features against Python's
`MelSpecFrontend.quantize_int8` on a few clips. The 4.8 M-MAC model also runs on the S2
reference kernels (it has no SIMD). Measure the latency on the board. The original ESP32
and the S3 have an FPU, and the S3 adds the vector instructions that ESP-NN uses.

## Regenerating

```bash
source /home/orlando/miniconda3/etc/profile.d/conda.sh && conda activate game_sfx
python scripts/vu2024_esp/build_manifests.py --ckpt logs/vu2024_repro/runs/<run>/checkpoints/epoch_001.ckpt
python scripts/vu2024_esp/frontend_norm.py            # only after changing the frontend
python src/train.py -m experiment=vu2024_tiny_kd trainer=gpu logger=csv seed=1,2,3 model.alpha=0.0,0.5
python scripts/vu2024_esp/evaluate.py --ckpt 'logs/vu2024_tiny_kd/multiruns/<date>/*/checkpoints/*.ckpt'
python scripts/vu2024_esp/export_tflite.py prepare --ckpt <chosen run>/checkpoints/epoch_XXX.ckpt
conda run -n gunshot_export python scripts/vu2024_esp/export_tflite.py convert
python scripts/vu2024_esp/make_golden.py              # C frontend check + firmware self-test clips
```

`convert` fails if int8 loses more than 0.01 AUC on any evaluation split.
