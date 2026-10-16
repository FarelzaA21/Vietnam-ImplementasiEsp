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
3. **live**: reads an INMP441 I2S mic at 16 kHz, keeps the last 6 s as a 374 x 32 int8 feature
   ring, and scores it every ~1 s:
   `t=12.3s level=-48.2 dBFS logit=-3.10 p=0.043 model=<ms>`, with `<<< GUNSHOT` when
   `logit >= VU_TINY_THRESHOLD_LOGIT`.

The log goes to UART0 and to the native USB port, so either USB connector works.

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
with the defaults above (pins 4/5/6, self-test on, no LED). On the computer the board is
plugged into:

```bash
pip install esptool pyserial
python -m esptool --chip esp32s3 --port /dev/ttyACM0 write_flash 0x0 prebuilt/vu_gunshot_s3_merged.bin
python -m serial.tools.miniterm /dev/ttyACM0 115200     # watch the log; Ctrl+] to quit
```

The port is `/dev/ttyACM0` or `/dev/ttyUSB0` on Linux, `COM5`-style on Windows and
`/dev/cu.usbmodem*` or `/dev/cu.usbserial-*` on macOS. If esptool cannot connect: hold `BOOT`,
tap `RST`, release `BOOT`, retry, then press `RST` after flashing.

For other pins, an LED or a different arena size, build from source instead.

## Build from source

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
- `arena used`: TFLite Micro on the host needs 157 KB; the default arena is 160 KB.
  If `AllocateTensors` fails, the log prints the largest free block.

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
