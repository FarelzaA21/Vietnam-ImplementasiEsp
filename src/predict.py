"""Run inference with a trained gunshot classifier checkpoint.

Usage examples (PowerShell):

    # Sample one file from each class folder under data/Gunshot audio dataset
    python src/predict.py --ckpt-path logs/train/runs/<run>/checkpoints/last.ckpt

    # Single file
    python src/predict.py --ckpt-path <ckpt> --input "data/Gunshot audio dataset/AK-47/1 (1).wav"

    # A directory of wav files
    python src/predict.py --ckpt-path <ckpt> --input "data/Gunshot audio dataset/AK-47"

    # Multiple explicit files + top-3 predictions
    python src/predict.py --ckpt-path <ckpt> --input a.wav b.wav --top-k 3
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List

import rootutils
import torch
from omegaconf import OmegaConf

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.components.gunshot_audio_dataset import (
    GunshotAudioDataset,
    _adjust_length,
    _load_waveform,
    _resample_waveform,
)
from src.models.components.crnn import CRNNBackbone
from src.models.components.mobilenet_v3 import MobileNetV3Backbone
from src.models.gunshot_crnn_module import GunshotCRNNLitModule
from src.models.gunshot_mobilenet_module import GunshotMobileNetLitModule


SUPPORTED_EXTENSIONS = (".wav", ".WAV")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict gunshot class from audio files.")
    parser.add_argument(
        "--ckpt-path",
        type=str,
        required=True,
        help="Path to a Lightning checkpoint (.ckpt) produced by train.py.",
    )
    parser.add_argument(
        "--input",
        type=str,
        nargs="*",
        default=None,
        help=(
            "One or more wav files / directories. "
            "If omitted, one sample is taken from each class folder under --data-dir."
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help=(
            "Root folder containing class subfolders. "
            "Defaults to the data_dir recorded in the training run's hydra config, "
            "falling back to 'data/Gunshot audio dataset'."
        ),
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=None,
        help="Override sample rate (Hz). Defaults to the value recorded at training time.",
    )
    parser.add_argument(
        "--clip-duration",
        type=float,
        default=None,
        help="Override clip duration (s). Defaults to the value recorded at training time.",
    )
    parser.add_argument("--top-k", type=int, default=3, help="Number of top predictions to print.")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="torch device to run inference on.",
    )
    return parser.parse_args()


def _load_training_config(ckpt_path: Path):
    """Return the OmegaConf training config saved next to the checkpoint, or None."""
    candidate = ckpt_path.parent.parent / ".hydra" / "config.yaml"
    if not candidate.exists():
        return None
    try:
        return OmegaConf.load(candidate)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] failed to parse {candidate}: {exc}", file=sys.stderr)
        return None


def _resolve_class_names(data_dir: Path) -> List[str]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    names = [path.name for path in sorted(data_dir.iterdir()) if path.is_dir()]
    if not names:
        raise FileNotFoundError(f"No class folders found under {data_dir}")
    return names


def _collect_input_files(inputs: List[str] | None, data_dir: Path) -> List[Path]:
    if not inputs:
        files: List[Path] = []
        for class_dir in sorted(data_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            for extension in SUPPORTED_EXTENSIONS:
                candidates = sorted(class_dir.glob(f"*{extension}"))
                if candidates:
                    files.append(candidates[0])
                    break
        if not files:
            raise FileNotFoundError(f"No audio files found under {data_dir}")
        return files

    paths: List[Path] = []
    for raw in inputs:
        candidate = Path(raw)
        if candidate.is_dir():
            for extension in SUPPORTED_EXTENSIONS:
                paths.extend(sorted(candidate.glob(f"*{extension}")))
        elif candidate.is_file():
            paths.append(candidate)
        else:
            raise FileNotFoundError(f"Input path does not exist: {candidate}")
    if not paths:
        raise FileNotFoundError("No audio files matched the provided inputs.")
    return paths


def _load_module(ckpt_path: Path, device: torch.device):
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hparams = checkpoint.get("hyper_parameters", {})
    net = hparams.get("net")

    if isinstance(net, MobileNetV3Backbone):
        module_cls = GunshotMobileNetLitModule
    elif isinstance(net, CRNNBackbone):
        module_cls = GunshotCRNNLitModule
    else:
        raise RuntimeError(
            "Unable to infer Lightning module class from checkpoint. "
            f"Found 'net' of type: {type(net).__name__}"
        )

    model = module_cls.load_from_checkpoint(str(ckpt_path), map_location=device)
    model.eval()
    model.to(device)
    return model, module_cls.__name__


def _load_clip(path: Path, sample_rate: int, clip_samples: int) -> torch.Tensor:
    clip_seconds = clip_samples / max(1, sample_rate)
    waveform, original_rate = _load_waveform(path, max_seconds=clip_seconds + 0.1)
    waveform = _resample_waveform(waveform, original_rate, sample_rate)
    waveform = _adjust_length(waveform, clip_samples)
    return waveform.unsqueeze(0).float()


@torch.no_grad()
def main() -> int:
    args = parse_args()

    ckpt_path = Path(args.ckpt_path)
    if not ckpt_path.exists():
        print(f"[error] checkpoint not found: {ckpt_path}", file=sys.stderr)
        return 1

    device = torch.device(args.device)
    model, module_name = _load_module(ckpt_path, device)

    train_cfg = _load_training_config(ckpt_path)

    cfg_sample_rate = None
    cfg_clip_duration = None
    cfg_data_dir = None
    if train_cfg is not None and "data" in train_cfg:
        cfg_sample_rate = train_cfg.data.get("sample_rate")
        cfg_clip_duration = train_cfg.data.get("clip_duration")
        cfg_data_dir = train_cfg.data.get("data_dir")

    net_sample_rate = getattr(model.net, "sample_rate", None)
    sample_rate = args.sample_rate or cfg_sample_rate or net_sample_rate or 41_100
    clip_duration = args.clip_duration if args.clip_duration is not None else (
        cfg_clip_duration if cfg_clip_duration is not None else 1.5
    )

    if net_sample_rate is not None and int(net_sample_rate) != int(sample_rate):
        print(
            f"[warn] backbone was built for sample_rate={net_sample_rate} but inference is "
            f"using {sample_rate}. Mel filterbank / hop will be miscalibrated — predictions "
            "will likely be wrong."
        )

    data_dir = Path(args.data_dir or cfg_data_dir or "data/Gunshot audio dataset")
    class_names = _resolve_class_names(data_dir)
    files = _collect_input_files(args.input, data_dir)

    num_classes = int(model.hparams.get("num_classes", len(class_names)))
    if num_classes != len(class_names):
        print(
            f"[warn] checkpoint num_classes={num_classes} differs from "
            f"{len(class_names)} discovered under {data_dir}. Using folder names anyway."
        )

    clip_samples = max(1, int(round(sample_rate * clip_duration)))
    top_k = min(args.top_k, len(class_names))

    print(f"Loaded {module_name} from {ckpt_path}")
    print(
        f"Device: {device} | sample_rate={sample_rate} | clip_duration={clip_duration}s"
        f" | data_dir={data_dir}"
    )
    print(f"Classes ({len(class_names)}): {class_names}")
    print("-" * 72)

    waveforms = [_load_clip(path, sample_rate, clip_samples) for path in files]
    batch = torch.stack(waveforms, dim=0).to(device)

    logits = model(batch)
    probabilities = torch.softmax(logits, dim=-1)
    top_probs, top_idx = probabilities.topk(k=top_k, dim=-1)

    correct = 0
    eligible = 0
    for file_path, file_probs, file_idx in zip(files, top_probs, top_idx):
        true_name = file_path.parent.name if file_path.parent.name in class_names else None
        predictions = [
            (class_names[int(i)], float(p)) for i, p in zip(file_idx.tolist(), file_probs.tolist())
        ]
        predicted = predictions[0][0]
        marker = ""
        if true_name is not None:
            eligible += 1
            if predicted == true_name:
                correct += 1
                marker = " [OK]"
            else:
                marker = f" [MISS, true={true_name}]"

        formatted = ", ".join(f"{name} ({prob:.3f})" for name, prob in predictions)
        print(f"{file_path}\n  -> {formatted}{marker}")

    if eligible:
        acc = correct / eligible
        print("-" * 72)
        print(f"Accuracy on {eligible} files with known labels: {acc:.3f} ({correct}/{eligible})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
