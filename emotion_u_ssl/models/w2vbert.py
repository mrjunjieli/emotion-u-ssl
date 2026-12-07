"""W2V-BERT 2.0 frontend with true per-sample length masking for SER."""

import os
from typing import Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoFeatureExtractor, AutoModel


class W2VBertFrontend(nn.Module):
    def __init__(
        self,
        model_name: str = "/home/junjie/w2v-bert-2.0",
        frozen: bool = True,
        sample_rate: int = 16000,
        gradient_checkpointing: bool = False,
        layerdrop: float = 0.0,
        max_input_samples: Optional[int] = None,
    ):
        super().__init__()
        self.sr = sample_rate
        self.frozen_encoder = frozen
        self.max_input_samples = max_input_samples

        local_only = os.path.isdir(model_name)
        self.processor = AutoFeatureExtractor.from_pretrained(
            model_name, local_files_only=local_only
        )
        self.encoder = AutoModel.from_pretrained(
            model_name, local_files_only=local_only
        )
        self.d_model = self.encoder.config.hidden_size
        self.num_layers = self.encoder.config.num_hidden_layers + 1

        if layerdrop is not None:
            self.encoder.config.layerdrop = layerdrop
        if gradient_checkpointing:
            self.encoder.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        if hasattr(self.encoder, "masked_spec_embed"):
            delattr(self.encoder, "masked_spec_embed")

        if frozen:
            self.freeze_encoder()
        else:
            self.unfreeze_encoder()

    def freeze_encoder(self) -> None:
        self.frozen_encoder = True
        for param in self.encoder.parameters():
            param.requires_grad = False
        self.encoder.eval()

    def unfreeze_encoder(self) -> None:
        self.frozen_encoder = False
        for param in self.encoder.parameters():
            param.requires_grad = True

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen_encoder:
            self.encoder.eval()
        else:
            self.encoder.train(mode)
        return self

    def _compute_frame_mask(
        self,
        attention_mask: Optional[torch.Tensor],
        output_len: int,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if attention_mask is None:
            return torch.ones((batch_size, output_len), dtype=torch.bool, device=device)
        input_lengths = attention_mask.sum(dim=-1).to(dtype=torch.long)
        if hasattr(self.encoder, "_get_feat_extract_output_lengths"):
            feat_lengths = self.encoder._get_feat_extract_output_lengths(input_lengths)
        else:
            # Fallback proportional scaling if encoder API differs
            max_in = max(int(attention_mask.shape[-1]), 1)
            feat_lengths = torch.ceil(input_lengths.float() * output_len / max_in).long()
        feat_lengths = feat_lengths.clamp(min=1, max=output_len).to(device=device)
        positions = torch.arange(output_len, device=device).unsqueeze(0)
        return positions < feat_lengths.unsqueeze(1)

    def forward(
        self, wavs: torch.Tensor, wavs_len: torch.Tensor
    ) -> Tuple[Tuple[torch.Tensor, ...], torch.Tensor]:
        """Extract all 25 hidden states and boolean frame_mask [B, T_out].

        Each waveform is sliced to its true length before SeamlessM4T feature
        extraction so padding never pollutes either self-attention or pooling.
        """
        device = wavs.device
        wavs_cpu = wavs.detach().cpu()
        lens_cpu = wavs_len.detach().cpu().tolist()

        wavs_list = []
        for wav, length in zip(wavs_cpu, lens_cpu):
            n = int(length)
            if self.max_input_samples is not None:
                n = min(n, self.max_input_samples)
            wavs_list.append(wav[:n].numpy())

        features = self.processor(
            wavs_list,
            return_tensors="pt",
            sampling_rate=self.sr,
            padding="longest",
            return_attention_mask=True,
        )
        input_features = features["input_features"].to(device)
        attention_mask = features.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        if self.frozen_encoder:
            with torch.no_grad():
                outputs = self.encoder(
                    input_features,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                    return_dict=True,
                )
        else:
            outputs = self.encoder(
                input_features,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
            )

        hidden_states = outputs.hidden_states
        output_len = hidden_states[-1].shape[1]
        frame_mask = self._compute_frame_mask(
            attention_mask=attention_mask,
            output_len=output_len,
            batch_size=wavs.shape[0],
            device=device,
        )
        return hidden_states, frame_mask
