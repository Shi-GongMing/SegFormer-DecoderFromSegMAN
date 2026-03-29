import argparse
import yaml
import torch

from models.segformer_b0 import build_segformer_b0


def parse_args():
    parser = argparse.ArgumentParser(description="Count model parameters")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to yaml config",
    )
    return parser.parse_args()


def load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def format_count(n: int):
    return f"{n:,} ({n / 1e6:.3f} M)"


def main():
    args = parse_args()
    cfg = load_config(args.config)

    model = build_segformer_b0(
        num_classes=cfg["num_classes"],
        in_chans=cfg["model"].get("in_chans", 3),
        decoder_dim=cfg["model"].get("decoder_dim", 256),
        drop_path_rate=cfg["model"].get("drop_path_rate", 0.1),
        dropout=cfg["model"].get("dropout", 0.1),
        decoder_type=cfg["model"].get("decoder_type", "segman_lite"),
    )

    total_params, trainable_params = count_parameters(model)
    model_size_mb = total_params * 4 / (1024 ** 2)  # float32 approx

    print("=" * 60)
    print(f"Config file    : {args.config}")
    print(f"Experiment     : {cfg.get('experiment_name', 'unknown')}")
    print(f"Decoder type   : {cfg['model'].get('decoder_type', 'segman_lite')}")
    print(f"Num classes    : {cfg.get('num_classes', 'unknown')}")
    print("-" * 60)
    print(f"Total params   : {format_count(total_params)}")
    print(f"Trainable      : {format_count(trainable_params)}")
    print(f"Model size     : ~{model_size_mb:.2f} MB (float32)")
    print("=" * 60)


if __name__ == "__main__":
    main()
