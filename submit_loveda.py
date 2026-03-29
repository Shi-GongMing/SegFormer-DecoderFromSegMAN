import os
import argparse
from pathlib import Path

import yaml
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F

from models.segformer_b0 import build_segformer_b0


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def parse_args():
    parser = argparse.ArgumentParser(description="LoveDA submission inference")
    parser.add_argument("--config", type=str, required=True, help="Path to yaml config")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--test_image_dir", type=str, required=True, help="LoveDA test image dir")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save predicted png masks")
    parser.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    parser.add_argument("--img_suffix", type=str, default=".png", help="Image suffix")
    return parser.parse_args()


def load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_model_from_cfg(cfg, device):
    model = build_segformer_b0(
        num_classes=cfg["num_classes"],
        in_chans=cfg["model"].get("in_chans", 3),
        decoder_dim=cfg["model"].get("decoder_dim", 256),
        drop_path_rate=cfg["model"].get("drop_path_rate", 0.1),
        dropout=cfg["model"].get("dropout", 0.1),
        decoder_type=cfg["model"].get("decoder_type", "segman_lite"),
    ).to(device)
    return model


def load_checkpoint(model, ckpt_path: str, device):
    checkpoint = torch.load(ckpt_path, map_location=device)

    if isinstance(checkpoint, dict):
        if "model" in checkpoint:
            state_dict = checkpoint["model"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            k = k[len("module."):]
        new_state_dict[k] = v

    missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
    print("Missing keys   :", len(missing))
    print("Unexpected keys:", len(unexpected))
    if len(missing) > 0:
        print("First missing keys   :", missing[:10])
    if len(unexpected) > 0:
        print("First unexpected keys:", unexpected[:10])


def preprocess_image(img: Image.Image, input_size):
    orig_w, orig_h = img.size
    target_h, target_w = input_size

    img = img.convert("RGB")
    img = img.resize((target_w, target_h), resample=Image.BILINEAR)

    arr = np.asarray(img).astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = arr.transpose(2, 0, 1)  # HWC -> CHW

    tensor = torch.from_numpy(arr).float().unsqueeze(0)
    return tensor, (orig_h, orig_w)


def get_test_images(test_image_dir: str, img_suffix: str):
    image_dir = Path(test_image_dir)
    paths = sorted(image_dir.glob(f"*{img_suffix}"))
    if len(paths) == 0:
        raise FileNotFoundError(f"No images found in {test_image_dir} with suffix {img_suffix}")
    return paths


@torch.no_grad()
def inference_one(model, image_tensor, orig_hw, device):
    image_tensor = image_tensor.to(device, non_blocking=True)

    if device.type == "cuda":
        with torch.cuda.amp.autocast():
            logits = model(image_tensor)
    else:
        logits = model(image_tensor)

    logits = F.interpolate(
        logits,
        size=orig_hw,
        mode="bilinear",
        align_corners=False,
    )

    pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    # training label: 0..6
    # LoveDA submission label: 1..7
    pred = pred + 1
    return pred


def main():
    args = parse_args()
    cfg = load_config(args.config)

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available, fallback to CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print(f"Config file  : {args.config}")
    print(f"Checkpoint   : {args.checkpoint}")
    print(f"Test dir     : {args.test_image_dir}")
    print(f"Output dir   : {args.output_dir}")
    print(f"Decoder type : {cfg['model'].get('decoder_type', 'segman_lite')}")
    print("=" * 60)

    model = build_model_from_cfg(cfg, device)
    load_checkpoint(model, args.checkpoint, device)
    model.eval()

    input_size = cfg["data"].get("val_size", [512, 512])
    image_paths = get_test_images(args.test_image_dir, args.img_suffix)

    for idx, image_path in enumerate(image_paths, 1):
        img = Image.open(image_path)
        image_tensor, orig_hw = preprocess_image(img, input_size)
        pred = inference_one(model, image_tensor, orig_hw, device)

        save_path = Path(args.output_dir) / f"{image_path.stem}.png"
        Image.fromarray(pred, mode="L").save(save_path)

        if idx % 50 == 0 or idx == len(image_paths):
            print(f"[{idx}/{len(image_paths)}] saved: {save_path.name}")

    print("Done.")
    print(f"Saved {len(image_paths)} png masks to: {args.output_dir}")


if __name__ == "__main__":
    main()
