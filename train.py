import argparse
import os
import urllib.request
from pathlib import Path

import torch
import yaml
from transformers import AutoTokenizer

from dataloaders.dataset import create_dataloader
from models.vit import VIT
from models.vlm import SeeMoreVLM
from utils import engine
from utils.helpers import set_seeds


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def resolve_device(device_name):
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def download_hf_parquet(data_cfg):
    data_dir = Path(data_cfg["dir"])
    data_dir.mkdir(parents=True, exist_ok=True)

    file_path = data_dir / data_cfg["parquet_file"]
    if not file_path.exists():
        print(f"[INFO] Downloading {file_path.name} from HuggingFace...")
        urllib.request.urlretrieve(data_cfg["url"], file_path)
        print("[INFO] Download complete.")
    else:
        print(f"[INFO] Found local dataset file: {file_path}")

    return str(file_path)


def main():
    parser = argparse.ArgumentParser(description="Train SeeMore VLM.")
    parser.add_argument("--config", default="configs/default_config.yaml", help="Path to YAML config.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seeds(cfg["seed"])

    device = resolve_device(cfg.get("device", "auto"))
    print(f"[INFO] Using device: {device}")

    checkpoint_dir = Path(cfg["checkpoint"]["dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = download_hf_parquet(cfg["data"])

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["tokenizer_name"])
    tokenizer.pad_token = tokenizer.eos_token

    train_dataloader, val_dataloader, _ = create_dataloader(
        data_path=parquet_path,
        tokenizer=tokenizer,
        batch_size=cfg["data"]["batch_size"],
        image_size=cfg["data"]["image_size"],
        num_worker=cfg["data"]["num_workers"],
        max_length=cfg["data"]["max_length"],
    )

    vision_encoder = VIT(
        embedding_dim=cfg["model"]["vision_embedding_dim"],
        num_classes=cfg["model"]["vision_num_classes"],
        num_layers=cfg["model"]["vision_num_layers"],
    )
    vlm_model = SeeMoreVLM(
        vision_encoder=vision_encoder,
        language_model_name=cfg["model"]["language_model_name"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        params=vlm_model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100)

    engine.train(
        model=vlm_model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        optimizer=optimizer,
        loss_fn=loss_fn,
        epochs=cfg["training"]["epochs"],
        device=device,
        checkpoint_dir=checkpoint_dir,
        best_name=cfg["checkpoint"]["best_name"],
        last_name=cfg["checkpoint"]["last_name"],
        use_amp=cfg["training"]["use_amp"],
        gradient_clip_norm=cfg["training"]["gradient_clip_norm"],
    )

    print(f"\n[INFO] Training complete. Best checkpoint: {checkpoint_dir / cfg['checkpoint']['best_name']}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
