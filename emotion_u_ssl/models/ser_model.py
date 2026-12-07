"""End-to-end SERModel combining W2VBertFrontend, GaussianDiag, and UncertaintyCosineHead."""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .gaussian_diag import GaussianDiag
from .heads import UncertaintyCosineHead
from .w2vbert import W2VBertFrontend


class SERModel(nn.Module):
    def __init__(
        self,
        frontend_args: Dict,
        pooling_args: Dict,
        head_args: Dict,
    ):
        super().__init__()
        self.frontend = W2VBertFrontend(**frontend_args)
        pooling_cfg = dict(pooling_args)
        pooling_cfg.setdefault("feat_dim", self.frontend.d_model)
        pooling_cfg.setdefault("layer_num", self.frontend.num_layers)
        self.pooling = GaussianDiag(**pooling_cfg)
        head_cfg = dict(head_args)
        head_cfg.setdefault("in_features", self.pooling.embed_dim)
        self.head = UncertaintyCosineHead(**head_cfg)

    def extract(
        self, wavs: torch.Tensor, wavs_len: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden_states, frame_mask = self.frontend(wavs, wavs_len)
        embeddings, variances = self.pooling(hidden_states, frame_mask=frame_mask)
        return embeddings, variances

    def forward(
        self,
        wavs: torch.Tensor,
        wavs_len: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        embeddings, variances = self.extract(wavs, wavs_len)
        logits = self.head(embeddings, variances, labels)
        return logits, embeddings, variances
