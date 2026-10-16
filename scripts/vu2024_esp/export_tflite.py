"""Export an ESP32 student to a fully-int8 TFLite model and firmware headers.

Two stages, because torch and TensorFlow live in different conda envs:

  prepare  (env game_sfx)        checkpoint -> ONNX (logit output), plus un-augmented log-mel
                                 features of every split (calibration + evaluation inputs)
  convert  (env gunshot_export)  ONNX -> NHWC saved_model (onnx2tf) -> int8 TFLite calibrated on
                                 the train split; int8-vs-fp32 check on every split; per-clip
                                 int8 scores for evaluate.py; C headers for esp-tflite-micro

The model outputs the gunshot LOGIT, not a probability: TFLite's int8 LOGISTIC is fixed to
steps of 1/256, too coarse near the high thresholds this detector runs at. The firmware
compares the dequantized logit with `VU_TINY_THRESHOLD_LOGIT`, which is picked on the int8
model's own validation scores (scripts/vu2024_esp/thresholds.py), never on a test split.

Usage:
    python scripts/vu2024_esp/export_tflite.py prepare --ckpt <run>/checkpoints/epoch_XXX.ckpt
    conda run -n gunshot_export python scripts/vu2024_esp/export_tflite.py convert
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from scripts.vu2024_esp.thresholds import pick_threshold  # noqa: E402

EXPORT_DIR = REPO_ROOT / "data" / "processed" / "vu2024_esp" / "export"
MANIFEST_DIR = REPO_ROOT / "data" / "processed" / "vu2024_esp" / "manifests"
FIRMWARE_DIR = REPO_ROOT / "deploy" / "esp32" / "vu_tiny_model"
DATA_YAML = REPO_ROOT / "configs" / "data" / "vu2024_audio.yaml"
ONNX_PATH = EXPORT_DIR / "vu_tiny.onnx"
TFLITE_PATH = EXPORT_DIR / "vu_tiny_int8.tflite"
SPLITS = ("train", "valid", "test_clips", "test_windows")

#: largest tolerated int8-vs-fp32 drop in AUC on any evaluation split.
MAX_AUC_DROP = 0.01


def prepare(ckpt: Path) -> None:
    import torch

    from scripts.vu2024_esp.evaluate import load_student, score_split
    from src.data.components.melspec_frontend import hann_window, mel_filterbank
    from src.data.components.vu2024_audio_dataset import VuAudioDataset

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    frontend = yaml.safe_load(DATA_YAML.read_text())["frontend"]
    net = load_student(ckpt, "cpu")

    # The exact tables the training frontend used; the export env has no torch.
    np.savez(
        EXPORT_DIR / "frontend_tables.npz",
        hann=hann_window(frontend["win_length"]).numpy(),
        mel_fb=mel_filterbank(
            frontend["sample_rate"], frontend["n_fft"], frontend["n_mels"], frontend["f_min"], frontend["f_max"]
        ).numpy(),
    )

    dummy = torch.zeros(1, 1, frontend["num_frames"], frontend["n_mels"])
    torch.onnx.export(
        net, dummy, ONNX_PATH, input_names=["input"], output_names=["logit"], opset_version=17, dynamo=False
    )

    for split in SPLITS:
        dataset = VuAudioDataset(str(MANIFEST_DIR / f"{split}.csv"), frontend)
        features = np.stack([dataset[i][0][0].numpy() for i in range(len(dataset))]).astype(np.float32)
        np.savez(
            EXPORT_DIR / f"{split}.npz",
            features=features,
            fp32_logits=score_split(net, dataset, "cpu").astype(np.float32),
            labels=np.array([label for _, label, _ in dataset.samples], dtype=np.int64),
            files=np.array([str(path) for path, _, _ in dataset.samples]),
        )
        print(f"{split:13s} {features.shape}")

    meta = {"checkpoint": str(ckpt.relative_to(REPO_ROOT)), "frontend": frontend}
    (EXPORT_DIR / "export_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {ONNX_PATH.relative_to(REPO_ROOT)} and split features")


def convert_to_tflite() -> None:
    import onnx2tf
    import tensorflow as tf

    workdir = Path(tempfile.mkdtemp(prefix="vu_tiny_export_"))
    try:
        saved_model = workdir / "saved_model"
        onnx2tf.convert(input_onnx_file_path=str(ONNX_PATH), output_folder_path=str(saved_model), non_verbose=True)
        calibration = np.load(EXPORT_DIR / "train.npz")["features"]

        def representative_dataset():
            for row in calibration:
                yield [row[None, :, :, None]]

        converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model))
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_dataset
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
        TFLITE_PATH.write_bytes(converter.convert())
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    print(f"wrote {TFLITE_PATH.relative_to(REPO_ROOT)} ({TFLITE_PATH.stat().st_size / 1024:.1f} KB)")


def make_interpreter():
    import tensorflow as tf

    # Reference kernels: the int8 arithmetic TFLite Micro reproduces, not XNNPack's.
    interpreter = tf.lite.Interpreter(
        model_content=TFLITE_PATH.read_bytes(),
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF,
    )
    interpreter.allocate_tensors()
    return interpreter


def run_int8(interpreter, features: np.ndarray) -> np.ndarray:
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    in_scale, in_zero = inp["quantization"]
    out_scale, out_zero = out["quantization"]
    logits = np.empty(len(features), dtype=np.float32)
    for index, feature in enumerate(features):
        q = np.clip(np.round(feature / in_scale) + in_zero, -128, 127).astype(np.int8)
        interpreter.set_tensor(inp["index"], q.reshape(inp["shape"]))
        interpreter.invoke()
        logits[index] = (float(interpreter.get_tensor(out["index"]).reshape(-1)[0]) - out_zero) * out_scale
    return logits


def auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Mann-Whitney ROC-AUC (ties count half); the export env has no sklearn."""
    pos, neg = scores[labels == 1], scores[labels == 0]
    greater = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(greater / (len(pos) * len(neg)))


def verify(interpreter) -> tuple[list[str], float]:
    """int8-vs-fp32 AUC per split; writes the per-clip int8 scores evaluate.py reads.

    Returns the problems found and the int8 threshold picked on `valid`.
    """
    rows, problems, threshold = [], [], float("nan")
    for split in SPLITS:
        data = np.load(EXPORT_DIR / f"{split}.npz")
        int8 = run_int8(interpreter, data["features"])
        if split == "valid":
            threshold = pick_threshold(data["labels"], int8)
        fp32, labels = data["fp32_logits"], data["labels"]
        drop = auc(labels, fp32) - auc(labels, int8)
        print(
            f"{split:13s} AUC fp32={auc(labels, fp32):.4f} int8={auc(labels, int8):.4f} drop={drop:+.4f}  "
            f"max |logit diff|={np.abs(fp32 - int8).max():.3f}"
        )
        if split != "train" and drop > MAX_AUC_DROP:
            problems.append(f"{split}: int8 AUC drop {drop:.4f} > {MAX_AUC_DROP}")
        rows += [f"{f},{split},{s:.6f}" for f, s in zip(data["files"], int8)]
    (EXPORT_DIR / "int8_scores.csv").write_text("file,split,score\n" + "\n".join(rows) + "\n")
    print(f"int8 threshold picked on valid: logit >= {threshold:.4f}")
    return problems, threshold


def op_report(interpreter) -> tuple[list[str], int]:
    """Builtin ops (for the MicroMutableOpResolver) and a peak-activation estimate.

    The estimate is max over ops of the activation bytes it touches (model input or some
    op's output; weights are excluded), which is what a ping-pong arena needs. TFLite
    Micro's planner adds bookkeeping, so size the arena from `arena_used_bytes()` on the board.
    """
    tensors = {t["index"]: t for t in interpreter.get_tensor_details()}
    op_details = interpreter._get_ops_details()
    activations = {d["index"] for d in interpreter.get_input_details()}
    activations |= {i for op in op_details for i in op["outputs"]}

    def nbytes(index: int) -> int:
        return int(np.prod(tensors[index]["shape"])) * np.dtype(tensors[index]["dtype"]).itemsize

    peak = max(
        sum(nbytes(i) for i in set(op["inputs"]) | set(op["outputs"]) if i in activations) for op in op_details
    )
    return sorted({op["op_name"] for op in op_details}), peak


def c_float(value: float) -> str:
    """C float literal; `{:.9g}` alone gives `0`/`1`, and `0f` does not compile."""
    text = f"{float(value):.9g}"
    if "." not in text and "e" not in text:
        text += ".0"
    return text + "f"


def c_array(name: str, values, ctype: str, per_line: int = 12, fmt=str) -> str:
    items = [fmt(v) for v in values]
    lines = [", ".join(items[i : i + per_line]) for i in range(0, len(items), per_line)]
    return f"const {ctype} {name}[{len(items)}] = {{\n    " + ",\n    ".join(lines) + "\n};\n"


def write_firmware(interpreter, ops: list[str], peak: int, threshold: float) -> None:
    meta = json.loads((EXPORT_DIR / "export_meta.json").read_text())
    fe = meta["frontend"]
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    in_scale, in_zero = inp["quantization"]
    out_scale, out_zero = out["quantization"]
    model = TFLITE_PATH.read_bytes()
    FIRMWARE_DIR.mkdir(parents=True, exist_ok=True)

    (FIRMWARE_DIR / "vu_tiny_model_data.h").write_text(
        "// Generated by scripts/vu2024_esp/export_tflite.py - do not edit.\n#pragma once\n#include <stdint.h>\n\n"
        f"extern const unsigned char g_vu_tiny_model[];\nextern const unsigned int g_vu_tiny_model_len;\n"
    )
    body = ", ".join(f"0x{b:02x}" for b in model)
    (FIRMWARE_DIR / "vu_tiny_model_data.cc").write_text(
        "// Generated by scripts/vu2024_esp/export_tflite.py - do not edit.\n"
        '#include "vu_tiny_model_data.h"\n\n'
        f"alignas(16) const unsigned char g_vu_tiny_model[] = {{{body}}};\n"
        f"const unsigned int g_vu_tiny_model_len = {len(model)};\n"
    )

    tables = np.load(EXPORT_DIR / "frontend_tables.npz")
    window, filterbank = tables["hann"], tables["mel_fb"]
    defines = {
        "VU_TINY_SAMPLE_RATE": fe["sample_rate"],
        "VU_TINY_N_FFT": fe["n_fft"],
        "VU_TINY_WIN_LENGTH": fe["win_length"],
        "VU_TINY_HOP_LENGTH": fe["hop_length"],
        "VU_TINY_N_MELS": fe["n_mels"],
        "VU_TINY_N_BINS": fe["n_fft"] // 2 + 1,
        "VU_TINY_NUM_FRAMES": fe["num_frames"],
        "VU_TINY_CONTEXT_SAMPLES": (fe["num_frames"] - 1) * fe["hop_length"] + fe["win_length"],
        "VU_TINY_LOG_OFFSET": c_float(fe["log_offset"]),
        "VU_TINY_NORM_MEAN": c_float(fe["norm_mean"]),
        "VU_TINY_NORM_STD": c_float(fe["norm_std"]),
        "VU_TINY_INPUT_SCALE": c_float(in_scale),
        "VU_TINY_INPUT_ZERO_POINT": int(in_zero),
        "VU_TINY_OUTPUT_SCALE": c_float(out_scale),
        "VU_TINY_OUTPUT_ZERO_POINT": int(out_zero),
        "VU_TINY_THRESHOLD_LOGIT": c_float(threshold),
        "VU_TINY_ARENA_ESTIMATE_BYTES": peak,
    }
    header = [
        "// Generated by scripts/vu2024_esp/export_tflite.py - do not edit.",
        f"// Model: {meta['checkpoint']}",
        "// Frontend (per window): x = pcm_s16 / 32768.0f; frame at HOP; x * hann; rfft(N_FFT);",
        "//   power = re^2 + im^2; mel = filterbank @ power; f = (logf(mel + LOG_OFFSET) - NORM_MEAN) / NORM_STD;",
        "//   q = clamp(roundf(f / INPUT_SCALE) + INPUT_ZERO_POINT, -128, 127)   (input layout [frame][mel])",
        "// Output: logit = (q_out - OUTPUT_ZERO_POINT) * OUTPUT_SCALE; gunshot if logit >= THRESHOLD_LOGIT.",
        f"// Ops for MicroMutableOpResolver: {', '.join(ops)}",
        "#pragma once\n",
        *[f"#define {k} {v}" for k, v in defines.items()],
        "",
        "extern const float g_vu_tiny_hann[VU_TINY_WIN_LENGTH];",
        "extern const float g_vu_tiny_mel_fb[VU_TINY_N_MELS * VU_TINY_N_BINS];",
        "",
    ]
    (FIRMWARE_DIR / "vu_tiny_frontend.h").write_text("\n".join(header))
    (FIRMWARE_DIR / "vu_tiny_frontend.c").write_text(
        "// Generated by scripts/vu2024_esp/export_tflite.py - do not edit.\n"
        '#include "vu_tiny_frontend.h"\n\n'
        + c_array("g_vu_tiny_hann", window, "float", 8, c_float)
        + "\n// Row-major [mel][bin].\n"
        + c_array("g_vu_tiny_mel_fb", filterbank.reshape(-1), "float", 8, c_float)
    )
    print(f"wrote firmware sources to {FIRMWARE_DIR.relative_to(REPO_ROOT)}/")


def convert() -> None:
    convert_to_tflite()
    interpreter = make_interpreter()
    problems, threshold = verify(interpreter)
    ops, peak = op_report(interpreter)
    print(f"ops: {', '.join(ops)}")
    print(f"model {TFLITE_PATH.stat().st_size / 1024:.1f} KB, peak activation estimate {peak / 1024:.1f} KB")
    write_firmware(interpreter, ops, peak, threshold)
    if problems:
        sys.exit("int8 check FAILED: " + "; ".join(problems))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--ckpt", type=Path, required=True)
    sub.add_parser("convert")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.ckpt.resolve())
    else:
        convert()


if __name__ == "__main__":
    main()
