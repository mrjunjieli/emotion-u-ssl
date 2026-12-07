# emotion-u-ssl

Uncertainty-Aware Self-Supervised Learning (`W2V-BERT 2.0` + `GaussianDiag` Bayesian pooling + Uncertainty-Aware CE Loss) for Speech Emotion Recognition on **IEMOCAP (4-class, 5-fold LOSO)**.

## Core Design

- **Frontend**: Local `w2v-bert-2.0` (25 hidden states, `d_model=1024`) with true per-utterance length masking.
- **Pooling (`GaussianDiag`)**: NoAdapter MHFA with per-head, per-dimension log-precision pooling and exact Bayesian frame masking (padded frames receive $-\infty$ before `logsumexp`, contributing exact zero precision to both $\mu_e$ and $\Sigma_e$).
- **2-Stage Training**:
  1. `configs/iemocap_s1_frozen.yaml`: Frozen W2V-BERT encoder, train `GaussianDiag` + `UncertaintyCosineHead`.
  2. `configs/iemocap_s2_ft.yaml`: Unfrozen joint fine-tuning with differential LR (`frontend_lr_ratio: 0.1`), gradient checkpointing, and AMP.
- **Loss**: Margin-free (`margin=0`) Uncertainty-Aware Cross-Entropy Loss (`K=1`, no Inter-TopK, no margin scheduling).
- **Uncertainty-Aware Inference** (`scripts/evaluate.py`, reusing the same trained checkpoint and classifier weights $W$):
  1. `standard_cos`: $S_c(x) = s_0 \cos(\mu_e, w_c)$
  2. `scheme_a1_uproj`: $\tilde{\mu}_e = (\Sigma_e + \eta\Sigma_C)^{-\alpha} \odot \mu_e,\; S_c(x) = s_0 \cos(\tilde{\mu}_e, w_c)$
  3. `scheme_a2_ucos`: Diagonal Mahalanobis cosine with $M_x = (\Sigma_e + \eta\Sigma_C)^{-1}$
  4. `scheme_b_probit`: Class-wise variance propagation $v_c(x) = \hat{w}_c^\top(\Sigma_e + \eta\Sigma_C)\hat{w}_c,\; S_c(x) = m_c(x) / \sqrt{1 + \gamma v_c(x)}$

## Quick Start (Physical GPU 2 Only)

```bash
# Run unit tests (CPU)
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" /home/junjie/.conda/envs/wespeaker/bin/python -m unittest tests/test_core.py -v

# Run full 5-fold LOSO on physical GPU 2
bash scripts/run_iemocap_5fold.sh 2
```
