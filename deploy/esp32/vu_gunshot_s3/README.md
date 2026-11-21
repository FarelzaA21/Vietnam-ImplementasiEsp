# vu_gunshot_s3: ESP-IDF firmware for the Vu student on an ESP32-S3

Flash-and-run firmware for the int8 TFLite Micro student in `../vu_tiny_model/` (10.6 k params,
28 KB `.tflite`). This replaces the 7.3 M-param AlexNet of the paper. The model and frontend
tables are compiled straight from that folder, so a re-export needs no copying. On the S3,
esp-tflite-micro uses the ESP-NN SIMD kernels automatically.

At boot it:

1. loads the model and prints the arena actually used;
2. **self-test**: streams two `test_windows` clips (`main/golden.bin`: one gunshot, one noise)
   through the on-device frontend and model, then prints the int8 features and logit next to the
   Python/TFLite values plus the timing per frame and per window. No microphone needed;
3. one of (menuconfig, "Vu gunshot detector"):
   - **PC stream** (`CONFIG_VU_PC_STREAM`, the default): waits on the console UART for 6 s
     windows of PCM sent by `host/stream_dataset.py` from wav files on the PC, runs the frontend
     and the model on the ESP32 and sends each logit back. See [PC stream testing](#pc-stream-testing);
   - **live** (`CONFIG_VU_LIVE_MIC`, turns PC stream off): reads an INMP441 I2S mic at 16 kHz,
     keeps the last 6 s as a 374 x 32 int8 feature ring, and scores it every ~1 s:
     `t=12.3s level=-48.2 dBFS logit=-3.10 p=0.043 model=<ms>`, with `<<< GUNSHOT` when
     `logit >= VU_TINY_THRESHOLD_LOGIT`.

The log goes to UART0 at **921600 baud** and to the native USB port. PC stream needs the UART
port (the USB-UART bridge); the log works on either connector.

## Wiring (INMP441 -> ESP32-S3, defaults; change in menuconfig)

| INMP441 | ESP32-S3 |
|---------|----------|
| VDD     | 3V3      |
| GND     | GND      |
| L/R     | GND (left slot) |
| SCK     | GPIO4    |
| WS      | GPIO5    |
| SD      | GPIO6    |

## Flash the prebuilt image (no ESP-IDF needed)

`prebuilt/vu_gunshot_s3_merged.bin` is bootloader + partition table + app in one file, built
with the defaults (self-test on, PC stream on, live mic off, 240 KB arena, console 921600 baud).
On the computer the board is plugged into:

```bash
pip install esptool pyserial
python -m esptool --chip esp32s3 --port /dev/ttyACM0 write_flash 0x0 prebuilt/vu_gunshot_s3_merged.bin
python -m serial.tools.miniterm /dev/ttyACM0 921600     # watch the log; Ctrl+] to quit
```

The port is `/dev/ttyACM0` or `/dev/ttyUSB0` on Linux, `COM5`-style on Windows and
`/dev/cu.usbmodem*` or `/dev/cu.usbserial-*` on macOS. If esptool cannot connect: hold `BOOT`,
tap `RST`, release `BOOT`, retry, then press `RST` after flashing.

For the live mic, other pins or an LED, build from source instead.

## Build from source

The current `dependencies.lock` and prebuilt image were built with ESP-IDF v6.1 and tested on an
ESP32-S3 board; the project was first written against v5.5.5.

```bash
# once: ESP-IDF v5.5.5 (what this project was built with)
mkdir -p ~/esp && cd ~/esp
curl -LO https://dl.espressif.com/github_assets/espressif/esp-idf/releases/download/v5.5.5/esp-idf-v5.5.5.zip
unzip -q esp-idf-v5.5.5.zip -x '*/.git/*' && rm esp-idf-v5.5.5.zip
export IDF_GITHUB_ASSETS="dl.espressif.com/github_assets"
~/esp/esp-idf-v5.5.5/install.sh esp32s3
sudo usermod -aG dialout $USER     # serial port access; log out and back in

# every shell
. ~/esp/esp-idf-v5.5.5/export.sh
cd deploy/esp32/vu_gunshot_s3
idf.py set-target esp32s3          # first time only; pulls esp-tflite-micro 1.4.1 (dependencies.lock)
idf.py menuconfig                  # "Vu gunshot detector": pins, gain, LED, arena
idf.py build
idf.py -p /dev/ttyACM0 flash monitor
idf.py merge-bin -o "$PWD/prebuilt/vu_gunshot_s3_merged.bin"   # refresh the prebuilt image
```

## What to check on the first boot

- `selftest ...: features differ N/11968 (max 1)`: the C frontend matches Python. A few values
  off by 1 is float rounding. On the PC, 304 clips gave 15 such values in total.
  `max` above 1 means the frontend is wrong.
- `logit X vs python Y`: should agree within about one output step (0.17). The gunshot clip
  (python 17.33) should print `GUNSHOT` and the noise clip (python 1.70) `noise`.
- Timing: the frontend must stay well under 16 ms per frame, or live audio is dropped.
  The model time sets the slowest useful `CONFIG_VU_INFER_EVERY_FRAMES`.
- `arena used`: on the S3, esp-tflite-micro with the ESP-NN kernels needs 233,936 B
  (`arena used 239532 of 245760 B` with the default 240 KB). The 157 KB that TFLite Micro needs
  on the host is not enough: a 160 KB arena fails `AllocateTensors` and the firmware stops there.
  If `AllocateTensors` fails, the log prints the largest free block.

Measured on an ESP32-S3 at 240 MHz: `features differ 0/11968 (max 0)` and the exact Python logit
on both clips, frontend 0.26 ms/frame, model 96 ms/window.

## PC stream testing

With `CONFIG_VU_PC_STREAM` the ESP32 scores wav files from the PC: the PC only sends PCM, the
log-mel frontend and the int8 model run on the board. Each file is prepared like a training clip
(mono mean, resampled to 16 kHz, first 6 s, zero-padded), about 2.5 s per file at 921600 baud.

```bash
pip install numpy pyserial soundfile scipy
# close idf.py monitor first: the script needs the port
python host/stream_dataset.py --port COM12 path/to/dataset --negative-dirs "*" --csv results/test.csv
```

- Labels come from folder names below the given folder: a file inside a folder named in
  `--positive-dirs` (default `gunshot,gunshots,gun_shot,positive,1`) is a gunshot,
  `--negative-dirs "*"` makes every other file noise.
- `--csv` is written row by row (`file, group, window, start_s, label, logit, p, gunshot,
  frontend_ms, model_ms`); `<name>_summary.txt` has the confusion matrix, accuracy, balanced
  accuracy, precision, recall, F1 and the share of each folder detected as a gunshot.
- `--resume` keeps the rows already in `--csv` and scores only the remaining files.
- `--all-windows` scores every consecutive 6 s window of long recordings, not only the first.
- `host/run_all_splits.bat [COM port]` (Windows) runs the `eval`, `val` and `train` folders of
  one dataset into `results/`, resuming where an interrupted run stopped; set `DATASET` in it.

Protocol, for other hosts: the PC sends `VUW1` and the ESP32 answers `VUR READY`; then 15 blocks
of 25 hops (25 x 256 s16le samples), each answered with `VUR ACK`; then the ESP32 prints
`VUR RESULT logit=... p=... gunshot=0|1 frontend_ms=... model_ms=...`. A block that does not
arrive within 3 s gives `VUR ERROR timeout ...` and the ESP32 waits for `VUW1` again.

## Live testing

- `level` is the mic RMS in dBFS over the last scoring period. The model trained on wavs with
  ±6 dB gain augmentation, so a level far off from the training audio can hurt more than
  the model does. If a nearby clap or a played-back gunshot barely moves `level`, lower
  `CONFIG_VU_MIC_SHIFT`; each step adds 6 dB.
- Playing the Vu test clips from a speaker is a quick smoke test. It is not a field
  evaluation: the speaker and the room change the spectrum.
- The held-out accuracy is low (AP about 0.44 on 4 gunshots; see `../README.md`). Expect
  false alarms and misses.

## Regenerating

After `export_tflite.py convert`:

```bash
python scripts/vu2024_esp/make_golden.py   # env game_sfx: C-vs-Python check + main/golden.bin
```

Then rebuild and refresh `prebuilt/`. Disabling `CONFIG_VU_RUN_SELFTEST` also leaves the
400 KB of clips out of flash.
