import contextlib
import hashlib
import io
import shutil
import tempfile
import unittest
from pathlib import Path

import torch

from src.sisa import SISA
from src.unlearning import unlearn_sample, unlearn_samples


class BatchUnlearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline_temp = tempfile.TemporaryDirectory(
            prefix="modelvault-batch-test-baseline-"
        )
        cls.baseline_dir = Path(cls.baseline_temp.name) / "baseline"
        cls.shards, cls.metadata = cls._make_partition()

        with contextlib.redirect_stdout(io.StringIO()):
            SISA(
                num_shards=3,
                num_slices=4,
                epochs=1,
                learning_rate=0.001,
                checkpoint_dir=str(cls.baseline_dir),
            ).train(cls.shards)

    @classmethod
    def tearDownClass(cls):
        cls.baseline_temp.cleanup()

    def setUp(self):
        self.output_temp = tempfile.TemporaryDirectory(
            prefix="modelvault-batch-test-output-"
        )
        self.test_root = Path(self.output_temp.name)

    def tearDown(self):
        self.output_temp.cleanup()

    @staticmethod
    def _sample_id(shard_id, slice_id, offset=0):
        return shard_id * 8 + slice_id * 2 + offset

    @staticmethod
    def _make_partition():
        torch.manual_seed(29)
        images = torch.randn(24, 1, 28, 28)
        labels = torch.arange(24, dtype=torch.long) % 10
        shards = []
        metadata = {}

        for shard_id in range(3):
            shard = []
            for slice_id in range(4):
                start = shard_id * 8 + slice_id * 2
                ids = torch.tensor([start, start + 1], dtype=torch.long)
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

        return shards, metadata

    @staticmethod
    def _tree_manifest(root):
        manifest = {}
        for path in sorted(root.rglob("*")):
            if path.is_file():
                manifest[path.relative_to(root).as_posix()] = (
                    hashlib.sha256(path.read_bytes()).hexdigest()
                )
        return manifest

    def _run_batch(self, sample_ids, name):
        output_dir = self.test_root / name
        models, stats = unlearn_samples(
            sample_ids,
            self.shards,
            self.metadata,
            source_checkpoint_dir=self.baseline_dir,
            output_checkpoint_dir=output_dir,
            epochs=1,
            learning_rate=0.001,
        )
        return models, stats, output_dir

    def _clean_shards(self, deleted_ids):
        deleted = set(deleted_ids)
        clean_shards = []
        for shard in self.shards:
            clean_shard = []
            for slice_data in shard:
                keep_mask = torch.tensor([
                    int(sample_id) not in deleted
                    for sample_id in slice_data["sample_ids"].tolist()
                ])
                clean_shard.append({
                    "images": slice_data["images"][keep_mask],
                    "labels": slice_data["labels"][keep_mask],
                    "sample_ids": slice_data["sample_ids"][keep_mask],
                })
            clean_shards.append(clean_shard)
        return clean_shards

    def _assert_matches_full_retraining(self, deleted_ids, output_dir):
        full_dir = self.test_root / "full-retraining"
        if full_dir.exists():
            full_dir = self.test_root / (
                "full-retraining-" + str(len(list(self.test_root.iterdir())))
            )

        with contextlib.redirect_stdout(io.StringIO()):
            reference_models = SISA(
                num_shards=3,
                num_slices=4,
                epochs=1,
                learning_rate=0.001,
                checkpoint_dir=str(full_dir),
            ).train(self._clean_shards(deleted_ids))

        for shard_id, reference_model in enumerate(reference_models):
            checkpoint = torch.load(
                output_dir / f"shard_{shard_id}" / "slice_3.pt",
                map_location="cpu",
                weights_only=True,
            )
            for key, value in reference_model.state_dict().items():
                self.assertTrue(
                    torch.equal(checkpoint["model_state_dict"][key], value),
                    f"Model mismatch for shard {shard_id}, parameter {key}",
                )

    def _assert_deleted_ids_absent(self, output_dir, stats):
        deleted = set(stats["deleted_sample_ids"])
        for shard_id, first_slice in (
            stats["earliest_affected_slice_by_shard"].items()
        ):
            for slice_id in range(first_slice, len(self.shards[shard_id])):
                checkpoint = torch.load(
                    output_dir / f"shard_{shard_id}" / f"slice_{slice_id}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                processed_ids = set(
                    checkpoint["processed_sample_ids"].tolist()
                )
                self.assertTrue(deleted.isdisjoint(processed_ids))
                self.assertEqual(
                    checkpoint["deleted_sample_ids"],
                    sorted(
                        sample_id
                        for sample_id in deleted
                        if self.metadata[sample_id]["shard_id"] == shard_id
                    ),
                )

    def test_single_deletion_at_slice_zero_and_later(self):
        source_before = self._tree_manifest(self.baseline_dir)

        for sample_id, expected_slice in (
            (self._sample_id(1, 0), 0),
            (self._sample_id(2, 3, 1), 3),
        ):
            with self.subTest(sample_id=sample_id):
                models, stats, output_dir = self._run_batch(
                    [sample_id],
                    f"single-{sample_id}",
                )
                shard_id = self.metadata[sample_id]["shard_id"]
                self.assertEqual(stats["affected_shards"], [shard_id])
                self.assertEqual(
                    stats["earliest_affected_slice_by_shard"][shard_id],
                    expected_slice,
                )
                self.assertEqual(
                    stats["replayed_slices_by_shard"][shard_id],
                    len(self.shards[shard_id]) - expected_slice,
                )
                self.assertIn(shard_id, models)
                self._assert_deleted_ids_absent(output_dir, stats)
                self._assert_matches_full_retraining([sample_id], output_dir)

        self.assertEqual(self._tree_manifest(self.baseline_dir), source_before)

    def test_multiple_deletions_replay_each_affected_shard_once(self):
        deleted_ids = [
            self._sample_id(0, 1, 0),
            self._sample_id(0, 1, 1),
            self._sample_id(0, 3, 0),
            self._sample_id(1, 0, 1),
            self._sample_id(2, 2, 0),
        ]
        source_before = self._tree_manifest(self.baseline_dir)

        _, stats, output_dir = self._run_batch(deleted_ids, "multi-shard")

        self.assertEqual(stats["deleted_sample_ids"], sorted(deleted_ids))
        self.assertEqual(stats["affected_shards"], [0, 1, 2])
        self.assertEqual(
            stats["earliest_affected_slice_by_shard"],
            {0: 1, 1: 0, 2: 2},
        )
        self.assertEqual(
            stats["replayed_slices_by_shard"],
            {0: 3, 1: 4, 2: 2},
        )
        self.assertEqual(stats["replayed_slices"], 9)
        self.assertEqual(stats["distinct_records_replayed"], 13)
        self.assertEqual(stats["sample_presentations"], 13)
        self._assert_deleted_ids_absent(output_dir, stats)
        self._assert_matches_full_retraining(deleted_ids, output_dir)
        self.assertEqual(self._tree_manifest(self.baseline_dir), source_before)

    def test_deletions_across_every_slice_of_a_shard(self):
        deleted_ids = [
            self._sample_id(0, slice_id)
            for slice_id in range(4)
        ]

        _, stats, output_dir = self._run_batch(deleted_ids, "every-slice")

        self.assertEqual(stats["affected_shards"], [0])
        self.assertEqual(
            stats["earliest_affected_slice_by_shard"],
            {0: 0},
        )
        self.assertEqual(stats["replayed_slices_by_shard"], {0: 4})
        self._assert_deleted_ids_absent(output_dir, stats)
        self._assert_matches_full_retraining(deleted_ids, output_dir)

    def test_empty_slice_is_a_safe_no_op_and_later_slices_replay(self):
        deleted_ids = [
            self._sample_id(1, 1, 0),
            self._sample_id(1, 1, 1),
        ]

        _, stats, output_dir = self._run_batch(deleted_ids, "empty-slice")

        self.assertEqual(
            stats["earliest_affected_slice_by_shard"],
            {1: 1},
        )
        self.assertEqual(stats["replayed_slices_by_shard"], {1: 3})
        self._assert_deleted_ids_absent(output_dir, stats)
        self._assert_matches_full_retraining(deleted_ids, output_dir)

    def test_unaffected_shard_and_preceding_checkpoints_are_byte_identical(self):
        deleted_ids = [self._sample_id(0, 2, 0)]
        source_before = self._tree_manifest(self.baseline_dir)

        _, stats, output_dir = self._run_batch(deleted_ids, "copy-safety")

        for slice_id in range(4):
            source_file = (
                self.baseline_dir / "shard_2" / f"slice_{slice_id}.pt"
            )
            output_file = (
                output_dir / "shard_2" / f"slice_{slice_id}.pt"
            )
            self.assertEqual(source_file.read_bytes(), output_file.read_bytes())

        for slice_id in (0, 1):
            source_file = (
                self.baseline_dir / "shard_0" / f"slice_{slice_id}.pt"
            )
            output_file = (
                output_dir / "shard_0" / f"slice_{slice_id}.pt"
            )
            self.assertEqual(source_file.read_bytes(), output_file.read_bytes())

        self.assertEqual(self._tree_manifest(self.baseline_dir), source_before)
        self.assertEqual(len(stats["source_checkpoint_sha256"]), 64)

    def test_invalid_empty_duplicate_and_unknown_ids_are_rejected(self):
        invalid_requests = (
            ([], ValueError),
            ([self._sample_id(0, 0), self._sample_id(0, 0)], ValueError),
            ([-1], ValueError),
            ([24], ValueError),
            ([True], TypeError),
            (["0"], TypeError),
        )

        for index, (sample_ids, error_type) in enumerate(invalid_requests):
            with self.subTest(sample_ids=sample_ids):
                with self.assertRaises(error_type):
                    unlearn_samples(
                        sample_ids,
                        self.shards,
                        self.metadata,
                        source_checkpoint_dir=self.baseline_dir,
                        output_checkpoint_dir=self.test_root / f"invalid-{index}",
                        epochs=1,
                    )

        missing_metadata = dict(self.metadata)
        del missing_metadata[self._sample_id(0, 0)]
        with self.assertRaisesRegex(ValueError, "metadata is missing"):
            unlearn_samples(
                [self._sample_id(0, 0)],
                self.shards,
                missing_metadata,
                source_checkpoint_dir=self.baseline_dir,
                output_checkpoint_dir=self.test_root / "missing-metadata",
                epochs=1,
            )

        missing_id = self._sample_id(0, 0, 1)
        partition_without_id = []
        for shard in self.shards:
            copied_shard = []
            for slice_data in shard:
                keep_mask = slice_data["sample_ids"] != missing_id
                copied_shard.append({
                    "images": slice_data["images"][keep_mask],
                    "labels": slice_data["labels"][keep_mask],
                    "sample_ids": slice_data["sample_ids"][keep_mask],
                })
            partition_without_id.append(copied_shard)

        with self.assertRaisesRegex(ValueError, "not found in the training partition"):
            unlearn_samples(
                [missing_id],
                partition_without_id,
                self.metadata,
                source_checkpoint_dir=self.baseline_dir,
                output_checkpoint_dir=self.test_root / "missing-partition-id",
                epochs=1,
            )

    def test_source_and_output_must_be_separate_and_output_must_be_new(self):
        with self.assertRaisesRegex(ValueError, "must be separate"):
            unlearn_samples(
                [0],
                self.shards,
                self.metadata,
                source_checkpoint_dir=self.baseline_dir,
                output_checkpoint_dir=self.baseline_dir,
                epochs=1,
            )

        existing_output = self.test_root / "existing-output"
        existing_output.mkdir()
        with self.assertRaises(FileExistsError):
            unlearn_samples(
                [0],
                self.shards,
                self.metadata,
                source_checkpoint_dir=self.baseline_dir,
                output_checkpoint_dir=existing_output,
                epochs=1,
            )
        self.assertEqual(list(existing_output.iterdir()), [])

    def test_single_sample_compatibility_wrapper(self):
        legacy_checkpoint_dir = self.test_root / "legacy"
        shutil_manifest = self._tree_manifest(self.baseline_dir)
        shutil.copytree(self.baseline_dir, legacy_checkpoint_dir)
        sample_id = self._sample_id(2, 1, 1)

        with contextlib.redirect_stdout(io.StringIO()):
            model, stats = unlearn_sample(
                sample_id,
                self.shards,
                self.metadata,
                checkpoint_dir=legacy_checkpoint_dir,
                epochs=1,
                learning_rate=0.001,
            )

        self.assertIsNotNone(model)
        self.assertEqual(stats["sample_id"], sample_id)
        self.assertEqual(stats["shard_id"], 2)
        self.assertEqual(stats["affected_slice"], 1)
        self.assertEqual(stats["replayed_slices"], 3)
        self.assertNotEqual(
            self._tree_manifest(legacy_checkpoint_dir),
            shutil_manifest,
        )
