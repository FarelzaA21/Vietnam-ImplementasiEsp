"""Score spectrogram images with a trained Vu et al. (2024) CNN and emit per-file logits.

Loads the backbone weights straight from a Lightning checkpoint (no trainer needed), applies
the exact eval transform the model was trained with, and writes `file, logit, probability`.
The logit is what the fusion stage consumes: the paper model's sigmoid saturates (hundreds of
noise clips at >= 0.9), and the logit keeps the ranking information a probability discards.

Usage:
    python scripts/vu2024_fusion/score_cnn.py --ckpt <run>/checkpoints/epoch_001.ckpt \
        --manifest data/processed/vu2024_fusion/manifests/urbansound8k.csv \
        --out data/processed/vu2024_fusion/cnn_scores/urbansound8k.csv
    python scripts/vu2024_fusion/score_cnn.py --ckpt ... --image-dir <dir with gunshot/ noise/> --out ...
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import yaml
from PIL import Image

from src.data.components.vu2024_spectrogram_dataset import build_transform
from src.models.components.vu2024_cnn import VuTransferCNN


def load_backbone(ckpt_path: str | Path, device: str = "cuda") -> tuple[VuTransferCNN, str]:
    """Rebuild the net from the run's resolved config and load its weights from the checkpoint.

    Returns the model in eval mode and the resize mode its datamodule used ("center_crop" for
    ResNet, "direct" otherwise), so scoring goes through the same transform as training.
    """
    ckpt_path = Path(ckpt_path)
    config_path = ckpt_path.parent.parent / ".hydra" / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"expected the run's resolved config at {config_path}")
    cfg = yaml.safe_load(config_path.read_text())
    architecture = cfg["model"]["net"]["architecture"]
    net = VuTransferCNN(architecture=architecture, pretrained=False, unfreeze=False)

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = {k[len("net.") :]: v for k, v in checkpoint["state_dict"].items() if k.startswith("net.")}
    missing, unexpected = net.load_state_dict(state, strict=True)
    assert not missing and not unexpected, (missing, unexpected)

    resize_mode = "center_crop" if "resnet" in architecture else "direct"
    return net.to(device).eval(), resize_mode


@torch.no_grad()
def score_images(
    net: VuTransferCNN,
    image_paths: Sequence[str | Path],
    resize_mode: str,
    device: str = "cuda",
    batch_size: int = 64,
) -> np.ndarray:
    """Logits, one per image, in input order."""
    transform = build_transform(image_size=224, train=False, color_jitter=0.0, resize_mode=resize_mode)
    logits: list[np.ndarray] = []
    for start in range(0, len(image_paths), batch_size):
        batch = []
        for path in image_paths[start : start + batch_size]:
            with Image.open(path) as image:
                batch.append(transform(image.convert("RGB")))
        out = net(torch.stack(batch).to(device))
        logits.append(out.float().cpu().numpy())
    return np.concatenate(logits) if logits else np.empty(0, dtype=np.float32)


def write_scores(out_path: str | Path, files: Iterable[str], logits: np.ndarray) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    probs = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    with out_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file", "logit", "probability"])
        for name, logit, prob in zip(files, logits, probs):
            writer.writerow([name, f"{logit:.6f}", f"{prob:.6f}"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path, help="CSV with an `image` column")
    source.add_argument("--image-dir", type=Path, help="directory searched recursively for *.jpg")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    if args.manifest:
        with args.manifest.open() as handle:
            rows = list(csv.DictReader(handle))
        keys = [row["file"] for row in rows]
        images = [row["image"] for row in rows]
    else:
        images = sorted(str(p) for p in args.image_dir.rglob("*.jpg"))
        keys = images

    net, resize_mode = load_backbone(args.ckpt, args.device)
    print(f"{args.ckpt.name}: {net.architecture}, resize_mode={resize_mode}, {len(images)} images")
    logits = score_images(net, images, resize_mode, args.device, args.batch_size)
    write_scores(args.out, keys, logits)
    print(f"wrote {args.out}  (logit range {logits.min():.2f} .. {logits.max():.2f})")


if __name__ == "__main__":
    main()
