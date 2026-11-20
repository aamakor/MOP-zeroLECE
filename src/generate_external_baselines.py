"""Generate same-image outputs from pretrained external enhancement baselines."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
BASELINE = ROOT / "baseline"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def import_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_state(model, checkpoint: Path):
    saved = torch.load(checkpoint, map_location="cpu")
    state = saved.get("params", saved) if isinstance(saved, dict) else saved
    try:
        model.load_state_dict(state)
    except RuntimeError:
        if all(key.startswith("module.") for key in state):
            state = {key[7:]: value for key, value in state.items()}
        else:
            state = {f"module.{key}": value for key, value in state.items()}
        model.load_state_dict(state)


def build_zero_dce(device):
    module = import_file("external_zero_dce_model", PROJECT / "Zero-DCE/Zero-DCE_code/model.py")
    model = module.enhance_net_nopool()
    load_state(model, BASELINE / "zero_dce/Epoch99.pth")
    model.to(device).eval()

    def infer(image):
        _, result, _ = model(image)
        return result

    return infer


def build_zero_dcepp(device):
    module = import_file("external_zero_dcepp_model", PROJECT / "Zero-DCE_extension/Zero-DCE++/model.py")
    model = module.enhance_net_nopool(12)
    load_state(model, BASELINE / "zero_dcepp/Epoch99.pth")
    model.to(device).eval()

    def infer(image):
        height, width = image.shape[-2:]
        pad_h = (-height) % 12
        pad_w = (-width) % 12
        padded = F.pad(image, (0, pad_w, 0, pad_h), mode="reflect")
        result, _ = model(padded)
        return result[..., :height, :width]

    return infer


def build_enlightengan(device):
    source = BASELINE / "source/EnlightenGAN"
    sys.path.insert(0, str(source))
    from models import networks

    options = SimpleNamespace(
        self_attention=True, use_norm=1, syn_norm=False, use_avgpool=0,
        tanh=False, times_residual=True, linear_add=False,
        latent_threshold=False, latent_norm=False, linear=False, skip=1,
    )
    # Instantiate the official generator directly; define_G hard-codes CUDA.
    model = networks.Unet_resize_conv(options, skip=True)
    load_state(model, BASELINE / "enlightengan/enlightening/200_net_G_A.pth")
    model.to(device).eval()

    def infer(image):
        normalized = image * 2 - 1
        red, green, blue = normalized[:, 0], normalized[:, 1], normalized[:, 2]
        gray = 1 - (0.299 * (red + 1) + 0.587 * (green + 1) +
                    0.114 * (blue + 1)) / 2
        result = model(normalized, gray.unsqueeze(1))
        if isinstance(result, (tuple, list)):
            result = result[0]
        return (result + 1) / 2

    return infer


def build_retinexformer(device):
    source = BASELINE / "source/Retinexformer"
    module = import_file(
        "external_retinexformer_arch",
        source / "basicsr/models/archs/RetinexFormer_arch.py",
    )

    model = module.RetinexFormer(in_channels=3, out_channels=3, n_feat=40,
                                stage=1, num_blocks=[1, 2, 2])
    load_state(model, BASELINE / "retinexformer/LOL_v2_real.pth")
    model.to(device).eval()

    def run_model(image):
        height, width = image.shape[-2:]
        pad_h = (-height) % 4
        pad_w = (-width) % 4
        padded = F.pad(image, (0, pad_w, 0, pad_h), mode="reflect")
        result = model(padded)
        return result[..., :height, :width]

    def infer(image):
        height, width = image.shape[-2:]
        tile = 1024
        overlap = 64
        if height <= tile and width <= tile:
            return run_model(image)

        stride = tile - overlap

        def positions(length):
            starts = list(range(0, max(length - tile, 0) + 1, stride))
            last = max(length - tile, 0)
            if not starts or starts[-1] != last:
                starts.append(last)
            return starts

        output = torch.zeros_like(image)
        weight = torch.zeros_like(image[:, :1])
        for top in positions(height):
            for left in positions(width):
                bottom = min(top + tile, height)
                right = min(left + tile, width)
                restored = run_model(image[..., top:bottom, left:right])
                output[..., top:bottom, left:right] += restored
                weight[..., top:bottom, left:right] += 1
        return output / weight.clamp_min(1)

    return infer


BUILDERS = {
    "zero_dce": build_zero_dce,
    "zero_dcepp": build_zero_dcepp,
    "enlightengan": build_enlightengan,
    "retinexformer": build_retinexformer,
}


def read_tensor(path: Path, device):
    image = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(device)


def save_tensor(tensor, path: Path):
    array = tensor.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    image = Image.fromarray(np.rint(array * 255).astype(np.uint8))
    path.parent.mkdir(parents=True, exist_ok=True)
    save_options = {"quality": 100, "subsampling": 0} if path.suffix.lower() in {".jpg", ".jpeg"} else {}
    image.save(path, **save_options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=tuple(BUILDERS),
                        default=list(BUILDERS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available()
                          else "cpu")
    images = sorted(path for path in args.input_dir.rglob("*")
                    if path.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise FileNotFoundError(f"No images found below {args.input_dir}")

    for method in args.methods:
        infer = BUILDERS[method](device)
        output_dir = args.output_root / method
        with torch.inference_mode():
            for source in tqdm(images, desc=method):
                destination = output_dir / source.relative_to(args.input_dir)
                if args.resume and destination.exists():
                    continue
                save_tensor(infer(read_tensor(source, device)), destination)
        del infer
        if device.type == "cuda":
            torch.cuda.empty_cache()
        produced = sum(1 for path in output_dir.rglob("*")
                       if path.suffix.lower() in IMAGE_EXTS)
        print(f"{method}: {produced}/{len(images)} outputs in {output_dir}")


if __name__ == "__main__":
    main()
