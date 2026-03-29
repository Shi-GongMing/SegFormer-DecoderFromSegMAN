''' 用于随时复制生成的py脚本'''

import yaml
from models.segformer_b0 import build_segformer_b0

cfg = yaml.safe_load(open("/root/SegFormerBackbone/configs/SegFormer-B0_loveDA.yaml", "r", encoding="utf-8"))

model = build_segformer_b0(
    num_classes=cfg["num_classes"],
    in_chans=cfg["model"].get("in_chans", 3),
    decoder_dim=cfg["model"].get("decoder_dim", 256),
    drop_path_rate=cfg["model"].get("drop_path_rate", 0.1),
    dropout=cfg["model"].get("dropout", 0.1),
    decoder_type=cfg["model"].get("decoder_type", "segman_lite"),
)

print(type(model.decode_head).__name__)