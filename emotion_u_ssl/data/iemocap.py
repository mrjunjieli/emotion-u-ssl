"""IEMOCAP 4-class 5-fold LOSO dataset loader with 80/20 stratified validation split."""

import json
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset

LABEL_MAP: Dict[str, int] = {
    "neu": 0,
    "hap": 1,
    "exc": 1,
    "ang": 2,
    "sad": 3,
}
CLASS_NAMES: List[str] = ["Neutral", "Happy", "Angry", "Sad"]


@dataclass(frozen=True)
class UtteranceItem:
    key: str
    wav_path: str
    label: int
    duration: float


def _read_jsonl(jsonl_path: str, wav_dir: str) -> List[UtteranceItem]:
    items: List[UtteranceItem] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            emo = row["emo"]
            if emo not in LABEL_MAP:
                continue
            wav_path = os.path.join(wav_dir, os.path.basename(row["wav"]))
            if not os.path.isfile(wav_path):
                raise FileNotFoundError(f"Missing IEMOCAP wav file: {wav_path}")
            items.append(
                UtteranceItem(
                    key=row["key"],
                    wav_path=wav_path,
                    label=LABEL_MAP[emo],
                    duration=float(row.get("length", 0.0)),
                )
            )
    return items


def stratified_split(
    items: List[UtteranceItem], val_ratio: float = 0.2, seed: int = 716
) -> Tuple[List[UtteranceItem], List[UtteranceItem]]:
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")
    rng = random.Random(seed)
    by_class: Dict[int, List[UtteranceItem]] = defaultdict(list)
    for item in items:
        by_class[item.label].append(item)

    train_items: List[UtteranceItem] = []
    val_items: List[UtteranceItem] = []
    for cls in sorted(by_class.keys()):
        cls_items = list(by_class[cls])
        rng.shuffle(cls_items)
        n_val = max(1, int(round(len(cls_items) * val_ratio)))
        val_items.extend(cls_items[:n_val])
        train_items.extend(cls_items[n_val:])

    rng.shuffle(train_items)
    rng.shuffle(val_items)
    return train_items, val_items


def load_iemocap_fold(
    fold: int,
    emobox_meta_dir: str = "/home/junjie/wespeaker_distentangle/emobox/data/iemocap",
    wav_dir: str = "/data/wespeaker_distentangle/downloads/IEMOCAP/wav",
    val_ratio: float = 0.2,
    seed: int = 716,
) -> Tuple[List[UtteranceItem], List[UtteranceItem], List[UtteranceItem]]:
    if fold not in (1, 2, 3, 4, 5):
        raise ValueError(f"fold must be 1..5, got {fold}")
    fold_dir = os.path.join(emobox_meta_dir, f"fold_{fold}")
    train_jsonl = os.path.join(fold_dir, f"iemocap_train_fold_{fold}.jsonl")
    test_jsonl = os.path.join(fold_dir, f"iemocap_test_fold_{fold}.jsonl")
    all_train = _read_jsonl(train_jsonl, wav_dir)
    test_items = _read_jsonl(test_jsonl, wav_dir)
    train_items, val_items = stratified_split(all_train, val_ratio=val_ratio, seed=seed)
    return train_items, val_items, test_items


class IEMOCAPDataset(Dataset):
    def __init__(
        self,
        items: List[UtteranceItem],
        sample_rate: int = 16000,
        max_duration_sec: Optional[float] = 10.0,
        random_crop: bool = False,
    ):
        self.items = items
        self.sample_rate = sample_rate
        self.max_samples = (
            int(round(max_duration_sec * sample_rate))
            if max_duration_sec is not None
            else None
        )
        self.random_crop = random_crop

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict:
        item = self.items[idx]
        audio, sr = sf.read(item.wav_path, dtype="float32")
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        wav = torch.from_numpy(np.ascontiguousarray(audio))
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)

        if self.max_samples is not None and wav.shape[0] > self.max_samples:
            if self.random_crop:
                start = random.randint(0, wav.shape[0] - self.max_samples)
            else:
                start = (wav.shape[0] - self.max_samples) // 2
            wav = wav[start : start + self.max_samples]

        return {
            "wav": wav,
            "length": int(wav.shape[0]),
            "label": item.label,
            "key": item.key,
        }


def collate_ser_batch(batch: List[Dict]) -> Dict:
    max_len = max(sample["length"] for sample in batch)
    batch_size = len(batch)
    wavs = torch.zeros((batch_size, max_len), dtype=torch.float32)
    wavs_len = torch.empty((batch_size,), dtype=torch.long)
    labels = torch.empty((batch_size,), dtype=torch.long)
    keys: List[str] = []

    for i, sample in enumerate(batch):
        length = sample["length"]
        wavs[i, :length] = sample["wav"]
        wavs_len[i] = length
        labels[i] = sample["label"]
        keys.append(sample["key"])

    return {
        "wavs": wavs,
        "wavs_len": wavs_len,
        "labels": labels,
        "keys": keys,
    }
