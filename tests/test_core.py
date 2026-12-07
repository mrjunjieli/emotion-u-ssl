import unittest

import numpy as np
import torch
import torch.nn.functional as F

from emotion_u_ssl.data import load_iemocap_fold
from emotion_u_ssl.eval import (
    compute_classification_metrics,
    estimate_cohort_variance,
    evaluate_all_methods,
    score_scheme_a1_uproj,
    score_scheme_a2_ucos,
    score_scheme_b_probit,
    score_standard_cosine,
)
from emotion_u_ssl.models import GaussianDiag, UncertaintyCosineHead


class CoreModuleTest(unittest.TestCase):
    def test_gaussian_diag_exact_bayesian_frame_mask(self):
        torch.manual_seed(716)
        pool = GaussianDiag(
            feat_dim=8,
            layer_num=3,
            head_num=4,
            compression_dim=5,
            embed_dim=6,
            pooling_head_chunk_size=2,
            pooling_checkpoint=False,
        ).eval()

        valid_len = 5
        padded_len = 9
        x_valid = torch.randn(1, valid_len, 3, 8)
        x_padded = torch.cat(
            [x_valid, torch.full((1, padded_len - valid_len, 3, 8), 123.45)], dim=1
        )
        mask = torch.zeros(1, padded_len, dtype=torch.bool)
        mask[:, :valid_len] = True

        mu_ref, var_ref = pool(x_valid, frame_mask=None)
        mu_pad, var_pad = pool(x_padded, frame_mask=mask)

        torch.testing.assert_close(mu_pad, mu_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(var_pad, var_ref, atol=1e-5, rtol=1e-5)
        self.assertTrue(torch.all(var_pad > 0))

    def test_uncertainty_cosine_head_gradients(self):
        torch.manual_seed(716)
        head = UncertaintyCosineHead(
            in_features=16, num_classes=4, scale=16.0, use_uncertainty_scale=True
        )
        emb = torch.randn(8, 16, requires_grad=True)
        cov = torch.rand(8, 16).add(0.1).requires_grad_()
        labels = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])

        logits = head(emb, cov, labels)
        self.assertEqual(logits.shape, (8, 4))
        loss = F.cross_entropy(logits, labels)
        loss.backward()

        self.assertIsNotNone(emb.grad)
        self.assertIsNotNone(cov.grad)
        self.assertIsNotNone(head.weight.grad)
        self.assertTrue(torch.isfinite(emb.grad).all())
        self.assertTrue(torch.isfinite(cov.grad).all())
        self.assertTrue(torch.isfinite(head.weight.grad).all())
        self.assertGreater(cov.grad.abs().sum().item(), 0.0)

        # Baseline (no uncertainty scale) does not backprop into covariance
        head_base = UncertaintyCosineHead(
            in_features=16, num_classes=4, scale=16.0, use_uncertainty_scale=False
        )
        emb2 = emb.detach().clone().requires_grad_()
        cov2 = cov.detach().clone().requires_grad_()
        F.cross_entropy(head_base(emb2, cov2, labels), labels).backward()
        self.assertIsNone(cov2.grad)

    def test_inference_schemes_reduce_to_cosine_and_can_change_argmax(self):
        rng = np.random.default_rng(716)
        mu = rng.normal(size=(20, 8))
        var = rng.uniform(0.05, 2.0, size=(20, 8))
        var_c = estimate_cohort_variance(var)
        weight = rng.normal(size=(4, 8))

        std = score_standard_cosine(mu, weight, scale=16.0)
        a1_zero = score_scheme_a1_uproj(mu, var, var_c, weight, scale=16.0, alpha=0.0, eta=1.0)
        a2_zero = score_scheme_a2_ucos(mu, var, var_c, weight, scale=16.0, alpha=0.0, eta=1.0)
        b_zero = score_scheme_b_probit(mu, var, var_c, weight, scale=16.0, gamma=0.0, eta=1.0)

        np.testing.assert_allclose(a1_zero, std, atol=1e-6)
        np.testing.assert_allclose(a2_zero, std, atol=1e-6)
        np.testing.assert_allclose(b_zero, std, atol=1e-6)

        # Construct a 2-dim, 2-class example where dim 0 has huge variance and dim 1 has tiny variance.
        # Class 0 aligns with dim 0 (slightly higher standard cosine), class 1 aligns with dim 1.
        w2 = np.array([[1.0, 0.0], [0.0, 1.0]])
        mu2 = np.array([[0.75, 0.66]])  # argmax standard cos -> class 0
        var2 = np.array([[10.0, 0.01]])
        var_c2 = np.array([0.01, 0.01])

        self.assertEqual(int(np.argmax(score_standard_cosine(mu2, w2))), 0)
        self.assertEqual(
            int(np.argmax(score_scheme_a1_uproj(mu2, var2, var_c2, w2, alpha=0.5, eta=0.1))),
            1,
        )
        self.assertEqual(
            int(np.argmax(score_scheme_a2_ucos(mu2, var2, var_c2, w2, alpha=0.5, eta=0.1))),
            1,
        )
        self.assertEqual(
            int(np.argmax(score_scheme_b_probit(mu2, var2, var_c2, w2, gamma=1.0, eta=0.1))),
            1,
        )

        # Full evaluator smoke check
        labels = rng.integers(0, 4, size=20)
        res = evaluate_all_methods(
            train_mu=mu,
            train_var=var,
            val_mu=mu,
            val_var=var,
            val_labels=labels,
            test_mu=mu,
            test_var=var,
            test_labels=labels,
            weight=weight,
            scale=16.0,
            alphas=(-0.5, 0.5),
            etas=(0.5, 1.0),
            gammas=(0.5, 1.0),
            probit_etas=(0.0, 0.5),
        )
        self.assertEqual(
            set(res["methods"].keys()),
            {"standard_cos", "scheme_a1_uproj", "scheme_a2_ucos", "scheme_b_probit"},
        )
        m = compute_classification_metrics(std, labels, num_classes=4)
        self.assertTrue(0.0 <= m["wa"] <= 1.0)
        self.assertTrue(0.0 <= m["ua"] <= 1.0)
        self.assertTrue(0.0 <= m["ece"] <= 1.0)

    def test_iemocap_5fold_integrity(self):
        seen_test_keys = set()
        for fold in range(1, 6):
            tr, va, te = load_iemocap_fold(fold=fold, val_ratio=0.2, seed=716)
            tr_k = {x.key for x in tr}
            va_k = {x.key for x in va}
            te_k = {x.key for x in te}
            self.assertEqual(len(tr_k & va_k), 0)
            self.assertEqual(len(tr_k & te_k), 0)
            self.assertEqual(len(va_k & te_k), 0)
            self.assertEqual(len(tr) + len(va) + len(te), 5531)
            val_frac = len(va) / (len(tr) + len(va))
            self.assertAlmostEqual(val_frac, 0.2, delta=0.01)
            seen_test_keys |= te_k
        self.assertEqual(len(seen_test_keys), 5531)


if __name__ == "__main__":
    unittest.main()
