import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.evaluation import (
    evaluate_ensemble_predictions,
    evaluate_three_models,
)


class TableLogitModel(nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.register_buffer("logits", torch.tensor(logits, dtype=torch.float32))

    def forward(self, images):
        indexes = images[:, 0].to(dtype=torch.long)
        return self.logits[indexes]


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.images = torch.tensor([[2.0], [0.0], [1.0], [3.0]])
        self.labels = torch.tensor([1, 0, 1, 0])
        self.original = [
            TableLogitModel([
                [4.0, 0.0],
                [0.0, 4.0],
                [0.0, 3.0],
                [3.0, 0.0],
            ])
        ]
        self.selective = [
            TableLogitModel([
                [2.0, 0.0],
                [0.0, 3.0],
                [0.0, 2.0],
                [2.0, 0.0],
            ])
        ]
        self.retrained = [
            TableLogitModel([
                [0.0, 2.0],
                [0.0, 3.0],
                [0.0, 2.0],
                [2.0, 0.0],
            ])
        ]

    def test_metrics_use_the_given_example_order_and_mean_probability_loss(self):
        metrics, probabilities = evaluate_ensemble_predictions(
            self.original,
            self.images,
            self.labels,
            torch.device("cpu"),
            batch_size=3,
        )
        expected = F.softmax(
            self.original[0].logits[
                self.images[:, 0].to(dtype=torch.long)
            ],
            dim=1,
        )
        expected_loss = F.nll_loss(
            expected.log(),
            self.labels,
            reduction="mean",
        ).item()

        self.assertTrue(torch.allclose(probabilities, expected))
        self.assertEqual(metrics["sample_count"], 4)
        self.assertEqual(metrics["accuracy_percent"], 100.0)
        self.assertAlmostEqual(
            metrics["mean_cross_entropy_loss"],
            expected_loss,
        )

    def test_all_model_pairs_include_test_and_forget_probability_comparisons(self):
        result = evaluate_three_models(
            self.original,
            self.selective,
            self.retrained,
            {
                "test": (self.images, self.labels),
                "forget": (self.images[:2], self.labels[:2]),
                "retain": (self.images[2:], self.labels[2:]),
            },
            torch.device("cpu"),
            batch_size=2,
        )

        pairwise = result["pairwise_comparisons"]
        self.assertEqual(
            set(pairwise),
            {
                "original_vs_selectively_unlearned",
                "original_vs_fully_retrained",
                "selectively_unlearned_vs_fully_retrained",
            },
        )
        for comparisons in pairwise.values():
            self.assertIn("test", comparisons)
            self.assertIn("forget", comparisons)
            for metrics in comparisons.values():
                self.assertIn("prediction_agreement_percent", metrics)
                self.assertIn(
                    "mean_absolute_probability_difference",
                    metrics,
                )
                self.assertIn(
                    "maximum_absolute_probability_difference",
                    metrics,
                )

        selective_full = pairwise[
            "selectively_unlearned_vs_fully_retrained"
        ]["forget"]
        self.assertLess(selective_full["prediction_agreement_percent"], 100.0)
        self.assertGreater(
            selective_full["maximum_absolute_probability_difference"],
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
