"""Margin-free Uncertainty-Aware Cosine Classification Head for SER.

Directly adapts the uncertainty scaling mechanism from wespeaker_u_ssl
(ArcMarginProduct_intertopk_subcenter_uncertainty) to closed-set emotion
classification with:
  - margin = 0.0 (no angular margin scheduling)
  - no sub-centers (K = 1) and no Inter-TopK penalty (k_top = 0)
  - differentiable sample-level uncertainty scale u(x) applied to cosine logits
    before standard CrossEntropyLoss.
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class UncertaintyCosineHead(nn.Module):
    def __init__(
        self,
        in_features: int = 256,
        num_classes: int = 4,
        scale: float = 16.0,
        use_uncertainty_scale: bool = True,
        use_exp_term: bool = True,
        gap_offset: float = 0.7,
        clamp_min: float = 0.2,
        clamp_max: float = 6.0,
        detach_uncertainty: bool = False,
    ):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.scale = float(scale)
        self.use_uncertainty_scale = bool(use_uncertainty_scale)
        self.use_exp_term = bool(use_exp_term)
        self.gap_offset = float(gap_offset)
        self.clamp_min = float(clamp_min)
        self.clamp_max = float(clamp_max)
        self.detach_uncertainty = bool(detach_uncertainty)

        self.weight = nn.Parameter(torch.empty(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.last_stats: Dict[str, float] = {}

    def cosine_logits(self, embeddings: torch.Tensor) -> torch.Tensor:
        cosine = F.linear(F.normalize(embeddings, dim=-1), F.normalize(self.weight, dim=-1))
        return cosine.clamp(-1.0 + 1.0e-7, 1.0 - 1.0e-7)

    def forward(
        self,
        embeddings: torch.Tensor,
        covariance: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        cosine = self.cosine_logits(embeddings)

        if not self.use_uncertainty_scale or covariance is None or labels is None:
            return cosine * self.scale

        with torch.no_grad():
            one_hot = F.one_hot(labels.long(), num_classes=self.num_classes).bool()
            target_cos = cosine.gather(1, labels.long().view(-1, 1))
            max_non_target = cosine.masked_fill(one_hot, float("-inf")).max(
                dim=1, keepdim=True
            ).values
            cosine_gap = target_cos - max_non_target
            intra = torch.exp(cosine.max(dim=1, keepdim=True).values)

        eps = 1.0e-6
        emb_f = embeddings.float()
        cov_f = covariance.float()
        gap_offset = -cosine_gap.float() + self.gap_offset
        cov_denom = (cov_f + gap_offset + eps).clamp_min(eps)
        numerator = emb_f.square().sum(dim=1, keepdim=True)
        denominator = (emb_f.square() * cov_denom).sum(dim=1, keepdim=True).clamp_min(eps)
        uncertainty_scale = torch.sqrt(numerator / denominator)

        if self.use_exp_term:
            multiplier = uncertainty_scale * torch.exp(cosine_gap.float() * intra.float())
        else:
            multiplier = uncertainty_scale

        multiplier = multiplier.clamp(min=self.clamp_min, max=self.clamp_max)
        if self.detach_uncertainty:
            multiplier = multiplier.detach()

        with torch.no_grad():
            self.last_stats = {
                "u_mean": float(multiplier.mean().item()),
                "u_min": float(multiplier.min().item()),
                "u_max": float(multiplier.max().item()),
                "u_std": float(multiplier.std(unbiased=False).item()),
                "eff_scale": float(multiplier.mean().item() * self.scale),
            }

        return (cosine * multiplier.to(dtype=cosine.dtype)) * self.scale
