import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import torch

from experiments.workload_benchmarks import (
    _ordered_training_tensors,
    build_deletion_cohorts,
    checkpoint_tree_sha256,
    run_workload,
)
from src.sisa import SISA


class WorkloadBenchmarkTests(unittest.TestCase):
    @staticmethod
    def _make_partition():
        torch.manual_seed(29)
        images = torch.randn(24, 1, 28, 28)
        labels = torch.arange(24, dtype=torch.long) % 10
        sample_ids = torch.arange(24)
        shards = []
        metadata = {}

        for shard_id in range(3):
            shard = []
            for slice_id in range(4):
                start = shard_id * 8 + slice_id * 2
                ids = sample_ids[start:start + 2]
                shard.append({
                    "images": images[ids],
                    "labels": labels[ids],
                    "sample_ids": ids,
                })
                for sample_id in ids.tolist():
                    metadata[sample_id] = {
                        "shard_id": shard_id,
                        "slice_id": slice_id,
                    }
            shards.append(shard)
        return images, labels, sample_ids, shards, metadata

    def test_seeded_cohorts_are_nested_and_balanced_by_location(self):
        sample_ids = torch.arange(120)
        metadata = {}
        for sample_id in sample_ids.tolist():
            cell = sample_id % 12
            metadata[sample_id] = {
                "shard_id": cell // 4,
                "slice_id": cell % 4,
            }

        first = build_deletion_cohorts(
            sample_ids,
            metadata,
            workload_sizes=(1, 10, 50),
            seed=1337,
        )
        second = build_deletion_cohorts(
            sample_ids,
            metadata,
            workload_sizes=(1, 10, 50),
            seed=1337,
        )

        self.assertEqual(first, second)
        self.assertEqual(first[1], first[10][:1])
        self.assertEqual(first[10], first[50][:10])
        for size, cohort in first.items():
            counts = {}
            for sample_id in cohort:
                location = metadata[sample_id]
                cell = (location["shard_id"], location["slice_id"])
                counts[cell] = counts.get(cell, 0) + 1
            self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)

    def test_multiple_workloads_preserve_the_same_baseline_checkpoints(self):
        images, labels, sample_ids, shards, metadata = self._make_partition()

        with tempfile.TemporaryDirectory(
            prefix="modelvault-stage2-test-"
        ) as temporary_root:
            temporary_root = Path(temporary_root)
            baseline_dir = temporary_root / "baseline"
            output_root = temporary_root / "outputs"
            output_root.mkdir()

            with contextlib.redirect_stdout(io.StringIO()):
                original_models = SISA(
                    num_shards=3,
                    num_slices=4,
                    epochs=1,
                    learning_rate=0.001,
                    checkpoint_dir=str(baseline_dir),
                ).train(shards)

            baseline_before = checkpoint_tree_sha256(baseline_dir)
            ordered_images, ordered_labels, ordered_ids = (
                _ordered_training_tensors(images, labels, sample_ids)
            )
            cohorts = build_deletion_cohorts(
                sample_ids,
                metadata,
                workload_sizes=(1, 5),
                seed=2026,
            )
            results = []

            with contextlib.redirect_stdout(io.StringIO()):
                for workload_size in (1, 5):
                    results.append(run_workload(
                        workload_size,
                        cohorts[workload_size],
                        shards,
                        metadata,
                        original_models,
                        baseline_dir,
                        output_root,
                        ordered_images,
                        ordered_labels,
                        ordered_ids,
                        images[:6],
                        labels[:6],
                        torch.device("cpu"),
                        epochs=1,
                        learning_rate=0.001,
                    ))

            baseline_after = checkpoint_tree_sha256(baseline_dir)
            self.assertEqual(baseline_before, baseline_after)
            self.assertEqual(
                [result["dataset_context"]["deleted_sample_count"]
                 for result in results],
                [1, 5],
            )
            self.assertEqual(
                results[1]["dataset_context"][
                    "remaining_training_sample_count"
                ],
                19,
            )
            for result in results:
                self.assertEqual(
                    result["checkpoint_hashes"]["baseline_source_sha256"],
                    baseline_before,
                )
                self.assertEqual(
                    set(result["metrics"]["pairwise_comparisons"]),
                    {
                        "original_vs_selectively_unlearned",
                        "original_vs_fully_retrained",
                        "selectively_unlearned_vs_fully_retrained",
                    },
                )
                self.assertIn(
                    "forget",
                    result["metrics"]["pairwise_comparisons"][
                        "selectively_unlearned_vs_fully_retrained"
                    ],
                )
                self.assertTrue(
                    result["checkpoint_hashes"]["selective_output_sha256"]
                )
                self.assertTrue(
                    result["checkpoint_hashes"][
                        "full_retraining_output_sha256"
                    ]
                )


if __name__ == "__main__":
    unittest.main()
