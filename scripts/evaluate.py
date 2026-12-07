"""Extract (mu_e, sigma_e^2) and evaluate Standard Cos / Scheme A1 / Scheme A2 / Scheme B."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from emotion_u_ssl.data import IEMOCAPDataset, collate_ser_batch, load_iemocap_fold
from emotion_u_ssl.eval import evaluate_all_methods
from emotion_u_ssl.models import SERModel


@torch.no_grad()
def extract_split(
    model: SERModel,
    items,
    sample_rate: int,
    max_eval_sec: float,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    enable_amp: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ds = IEMOCAPDataset(
        items,
        sample_rate=sample_rate,
        max_duration_sec=max_eval_sec,
        random_crop=False,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_ser_batch,
        drop_last=False,
    )
    model.eval()
    mus, vars_, labels = [], [], []
    for batch in loader:
        wavs = batch["wavs"].to(device, non_blocking=True)
        wavs_len = batch["wavs_len"].to(device, non_blocking=True)
        with torch.amp.autocast(
            device_type=device.type, enabled=enable_amp and device.type == "cuda"
        ):
            mu, var = model.extract(wavs, wavs_len)
        mus.append(mu.float().cpu().numpy())
        vars_.append(var.float().cpu().numpy())
        labels.append(batch["labels"].numpy())
    return (
        np.concatenate(mus, axis=0),
        np.concatenate(vars_, axis=0),
        np.concatenate(labels, axis=0),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True, type=str)
    parser.add_argument("--fold", default=None, type=int, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--select_metric", default="ua", choices=["wa", "ua", "macro_f1"])
    parser.add_argument("--batch_size", default=8, type=int)
    parser.add_argument("--out_dir", default=None, type=str)
    parser.add_argument("--reextract", action="store_true")
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    fold = int(args.fold if args.fold is not None else ckpt["fold"])
    out_dir = Path(args.out_dir or ckpt_path.parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "embeddings_cache.npz"

    weight = ckpt["model"]["head.weight"].float().cpu().numpy()
    scale = float(cfg["head_args"].get("scale", 16.0))
    num_classes = int(cfg["head_args"].get("num_classes", 4))

    if cache_path.is_file() and not args.reextract:
        print(f"[INFO] Loading cached embeddings from {cache_path}", flush=True)
        data = np.load(cache_path)
        train_mu, train_var = data["train_mu"], data["train_var"]
        val_mu, val_var, val_y = data["val_mu"], data["val_var"], data["val_y"]
        test_mu, test_var, test_y = data["test_mu"], data["test_var"], data["test_y"]
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(
            f"[INFO] Extracting fold {fold} embeddings on {device} "
            f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})",
            flush=True,
        )
        data_cfg = cfg["data"]
        train_items, val_items, test_items = load_iemocap_fold(
            fold=fold,
            emobox_meta_dir=data_cfg["emobox_meta_dir"],
            wav_dir=data_cfg["wav_dir"],
            val_ratio=float(data_cfg.get("val_ratio", 0.2)),
            seed=int(cfg.get("seed", 716)),
        )
        model = SERModel(
            frontend_args=cfg["frontend_args"],
            pooling_args=cfg["pooling_args"],
            head_args=cfg["head_args"],
        )
        model.load_state_dict(ckpt["model"], strict=True)
        model.to(device).eval()

        sr = int(data_cfg.get("sample_rate", 16000))
        max_eval_sec = float(data_cfg.get("max_eval_sec", 35.0))
        nw = int(data_cfg.get("num_workers", 4))
        enable_amp = bool(cfg["train"].get("enable_amp", True))

        train_mu, train_var, train_y = extract_split(
            model, train_items, sr, max_eval_sec, args.batch_size, nw, device, enable_amp
        )
        val_mu, val_var, val_y = extract_split(
            model, val_items, sr, max_eval_sec, args.batch_size, nw, device, enable_amp
        )
        test_mu, test_var, test_y = extract_split(
            model, test_items, sr, max_eval_sec, args.batch_size, nw, device, enable_amp
        )
        np.savez(
            cache_path,
            train_mu=train_mu,
            train_var=train_var,
            train_y=train_y,
            val_mu=val_mu,
            val_var=val_var,
            val_y=val_y,
            test_mu=test_mu,
            test_var=test_var,
            test_y=test_y,
        )

    results = evaluate_all_methods(
        train_mu=train_mu,
        train_var=train_var,
        val_mu=val_mu,
        val_var=val_var,
        val_labels=val_y,
        test_mu=test_mu,
        test_var=test_var,
        test_labels=test_y,
        weight=weight,
        scale=scale,
        select_metric=args.select_metric,
        num_classes=num_classes,
    )
    results["fold"] = fold
    results["ckpt"] = str(ckpt_path)

    out_json = out_dir / "eval_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n=== Fold {fold} Evaluation Summary (selected on val {args.select_metric}) ===")
    print(f"{'Method':<18} | {'Best Params':<26} | {'Test WA':>8} | {'Test UA':>8} | {'Macro-F1':>8} | {'ECE':>7} | {'NLL':>7}")
    print("-" * 102)
    for name, info in results["methods"].items():
        t = info["test"]
        p_str = ", ".join(f"{k}={v}" for k, v in info["best_params"].items()) or "-"
        print(
            f"{name:<18} | {p_str:<26} | {t['wa']*100:7.2f}% | {t['ua']*100:7.2f}% | "
            f"{t['macro_f1']*100:7.2f}% | {t['ece']:7.4f} | {t['nll']:7.4f}"
        )
    print(f"\nSaved detailed results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
