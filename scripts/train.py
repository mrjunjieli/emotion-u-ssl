"""Two-stage trainer for Uncertainty-Aware SSL Speech Emotion Recognition."""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from emotion_u_ssl.data import IEMOCAPDataset, collate_ser_batch, load_iemocap_fold
from emotion_u_ssl.eval import compute_classification_metrics, score_standard_cosine
from emotion_u_ssl.models import SERModel
from emotion_u_ssl.utils import set_seed


def build_optimizer(model: SERModel, cfg_train: dict) -> torch.optim.Optimizer:
    base_lr = float(cfg_train["lr"])
    frontend_lr = base_lr * float(cfg_train.get("frontend_lr_ratio", 1.0))
    weight_decay = float(cfg_train.get("weight_decay", 1.0e-4))

    frontend_params = [p for p in model.frontend.parameters() if p.requires_grad]
    other_params = [
        p
        for name, p in model.named_parameters()
        if p.requires_grad and not name.startswith("frontend.")
    ]

    param_groups = []
    if other_params:
        param_groups.append({"params": other_params, "lr": base_lr, "base_lr": base_lr})
    if frontend_params:
        param_groups.append(
            {"params": frontend_params, "lr": frontend_lr, "base_lr": frontend_lr}
        )
    return torch.optim.AdamW(param_groups, weight_decay=weight_decay)


def update_lr(
    optimizer: torch.optim.Optimizer,
    step: int,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float,
) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        factor = float(step + 1) / float(warmup_steps)
    else:
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        progress = min(max(progress, 0.0), 1.0)
        factor = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (
            1.0 + math.cos(math.pi * progress)
        )
    for group in optimizer.param_groups:
        group["lr"] = group["base_lr"] * factor
    return optimizer.param_groups[0]["lr"]


@torch.no_grad()
def evaluate_val(
    model: SERModel,
    loader: DataLoader,
    device: torch.device,
    enable_amp: bool,
    num_classes: int,
) -> dict:
    model.eval()
    all_mu = []
    all_labels = []
    for batch in loader:
        wavs = batch["wavs"].to(device, non_blocking=True)
        wavs_len = batch["wavs_len"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=enable_amp and device.type == "cuda"):
            mu, _ = model.extract(wavs, wavs_len)
        all_mu.append(mu.float().cpu().numpy())
        all_labels.append(batch["labels"].numpy())

    mu_arr = np.concatenate(all_mu, axis=0)
    labels_arr = np.concatenate(all_labels, axis=0)
    weight = model.head.weight.detach().float().cpu().numpy()
    logits = score_standard_cosine(mu_arr, weight, scale=model.head.scale)
    return compute_classification_metrics(logits, labels_arr, num_classes=num_classes)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--fold", required=True, type=int, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--init_ckpt", default=None, type=str)
    parser.add_argument("--exp_dir", default=None, type=str)
    parser.add_argument("--max_epochs", default=None, type=int)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg.get("seed", 716))
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device} | CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)

    stage_name = cfg.get("stage_name", "train")
    exp_dir = Path(
        args.exp_dir or os.path.join(cfg.get("exp_root", "exp/iemocap"), f"fold_{args.fold}", stage_name)
    )
    exp_dir.mkdir(parents=True, exist_ok=True)
    with open(exp_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    data_cfg = cfg["data"]
    train_items, val_items, _ = load_iemocap_fold(
        fold=args.fold,
        emobox_meta_dir=data_cfg["emobox_meta_dir"],
        wav_dir=data_cfg["wav_dir"],
        val_ratio=float(data_cfg.get("val_ratio", 0.2)),
        seed=seed,
    )
    print(
        f"[INFO] Fold {args.fold} | train={len(train_items)} | val={len(val_items)}",
        flush=True,
    )

    train_ds = IEMOCAPDataset(
        train_items,
        sample_rate=int(data_cfg.get("sample_rate", 16000)),
        max_duration_sec=data_cfg.get("max_train_sec", 10.0),
        random_crop=True,
    )
    val_ds = IEMOCAPDataset(
        val_items,
        sample_rate=int(data_cfg.get("sample_rate", 16000)),
        max_duration_sec=data_cfg.get("max_eval_sec", 35.0),
        random_crop=False,
    )

    train_cfg = cfg["train"]
    num_workers = int(data_cfg.get("num_workers", 4))
    train_loader = DataLoader(
        train_ds,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_ser_batch,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(train_cfg.get("eval_batch_size", train_cfg["batch_size"])),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_ser_batch,
        drop_last=False,
    )

    model = SERModel(
        frontend_args=cfg["frontend_args"],
        pooling_args=cfg["pooling_args"],
        head_args=cfg["head_args"],
    )
    if args.init_ckpt:
        ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        state = ckpt["model"] if "model" in ckpt else ckpt
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(
            f"[INFO] Loaded init_ckpt={args.init_ckpt} | missing={len(missing)} unexpected={len(unexpected)}",
            flush=True,
        )
    model.to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[INFO] Params: trainable={trainable_params:,} / total={total_params:,}",
        flush=True,
    )

    optimizer = build_optimizer(model, train_cfg)
    criterion = nn.CrossEntropyLoss()

    epochs = int(args.max_epochs if args.max_epochs is not None else train_cfg["epochs"])
    grad_accum = int(train_cfg.get("grad_accum_steps", 1))
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    total_steps = epochs * steps_per_epoch
    warmup_steps = int(float(train_cfg.get("warmup_epochs", 1)) * steps_per_epoch)
    min_lr_ratio = float(train_cfg.get("min_lr_ratio", 0.01))
    max_grad_norm = float(train_cfg.get("max_grad_norm", 5.0))
    enable_amp = bool(train_cfg.get("enable_amp", True)) and device.type == "cuda"
    select_metric = str(train_cfg.get("select_metric", "ua"))
    num_classes = int(cfg["head_args"].get("num_classes", 4))

    scaler = torch.amp.GradScaler("cuda", enabled=enable_amp)

    best_score = -1.0
    history = []
    global_step = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for batch_idx, batch in enumerate(train_loader, start=1):
            wavs = batch["wavs"].to(device, non_blocking=True)
            wavs_len = batch["wavs_len"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=enable_amp):
                logits, _, _ = model(wavs, wavs_len, labels)
                loss = criterion(logits, labels) / grad_accum

            scaler.scale(loss).backward()

            if batch_idx % grad_accum == 0 or batch_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_grad_norm
                )
                lr_now = update_lr(
                    optimizer, global_step, total_steps, warmup_steps, min_lr_ratio
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

            running_loss += float(loss.item()) * grad_accum * labels.size(0)
            running_correct += int((logits.argmax(dim=1) == labels).sum().item())
            running_total += int(labels.size(0))

        train_loss = running_loss / max(running_total, 1)
        train_acc = running_correct / max(running_total, 1)
        val_metrics = evaluate_val(model, val_loader, device, enable_amp, num_classes)
        elapsed = time.time() - t0

        u_stats = model.head.last_stats
        u_str = (
            f" | u_mean={u_stats['u_mean']:.3f} eff_s={u_stats['eff_scale']:.1f}"
            if u_stats
            else ""
        )
        print(
            f"[Epoch {epoch:02d}/{epochs:02d}] {elapsed:5.1f}s | "
            f"loss={train_loss:.4f} train_wa={train_acc*100:.2f}% | "
            f"val_wa={val_metrics['wa']*100:.2f}% val_ua={val_metrics['ua']*100:.2f}% "
            f"val_f1={val_metrics['macro_f1']*100:.2f}%{u_str}",
            flush=True,
        )

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_wa": train_acc,
            "val": val_metrics,
            "u_stats": u_stats,
        }
        history.append(record)

        ckpt_payload = {
            "epoch": epoch,
            "fold": args.fold,
            "config": cfg,
            "model": model.state_dict(),
            "val_metrics": val_metrics,
        }
        torch.save(ckpt_payload, exp_dir / "last.pt")

        if val_metrics[select_metric] > best_score:
            best_score = val_metrics[select_metric]
            torch.save(ckpt_payload, exp_dir / "best.pt")

    with open(exp_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(
        f"[DONE] Fold {args.fold} {stage_name} | best val {select_metric}={best_score*100:.2f}% -> {exp_dir / 'best.pt'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
