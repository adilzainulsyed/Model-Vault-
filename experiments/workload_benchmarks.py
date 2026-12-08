import hashlib
import json
import platform
import random
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import torch

from src.dataset import load_mnist
from src.evaluation import evaluate_three_models
from src.partitioner import partition_dataset
from src.retraining import full_retrain_samples
from src.sisa import SISA
from src.unlearning import unlearn_samples


NUM_SHARDS = 5
NUM_SLICES = 5
EPOCHS = 2
LEARNING_RATE = 0.001
BATCH_SIZE = 128
PARTITION_SEED = 42
COHORT_SEED = 2026
WORKLOAD_SIZES = (1, 10, 50, 100, 500)

TIMING_BOUNDARIES = {
    "selective_end_to_end": (
        "unlearn_samples wall time: ID and metadata validation, source-tree "
        "hashing, copying baseline checkpoints, checkpoint restore, replay, "
        "checkpoint writes, and final source-tree verification."
    ),
    "selective_training_only": (
        "Sum of train_slice calls during selective replay; excludes checkpoint "
        "hashing, copying, loading, and saving."
    ),
    "full_retraining_end_to_end": (
        "full_retrain_samples wall time: deletion-set filtering, SISA/model "
        "initialization, training, and checkpoint writes."
    ),
    "full_retraining_training_only": (
        "Sum of train_slice calls across all shards during full retraining; "
        "excludes deletion filtering, initialization, and checkpoint I/O."
    ),
    "shared_setup": (
        "Initial baseline training and model evaluation are excluded from "
        "per-workload method timings."
    ),
}


def build_deletion_cohorts(
    sample_ids,
    metadata,
    workload_sizes=WORKLOAD_SIZES,
    seed=COHORT_SEED,
):
    """Build nested, seeded cohorts balanced over shard/slice locations."""
    ids = [int(sample_id) for sample_id in sample_ids.tolist()]
    if len(set(ids)) != len(ids):
        raise ValueError("Training sample IDs must be unique")

    by_location = {}
    for sample_id in ids:
        location = metadata.get(sample_id)
        if not isinstance(location, dict):
            raise ValueError(
                f"Partition metadata is missing sample ID {sample_id}"
            )
        cell = (location["shard_id"], location["slice_id"])
        by_location.setdefault(cell, []).append(sample_id)

    rng = random.Random(seed)
    cells = sorted(by_location)
    rng.shuffle(cells)
    for cell in cells:
        rng.shuffle(by_location[cell])

    ordered_ids = []
    cursors = {cell: 0 for cell in cells}
    while True:
        added = False
        for cell in cells:
            cursor = cursors[cell]
            if cursor < len(by_location[cell]):
                ordered_ids.append(by_location[cell][cursor])
                cursors[cell] += 1
                added = True
        if not added:
            break

    cohorts = {}
    for size in workload_sizes:
        if size <= 0 or size > len(ordered_ids):
            raise ValueError(
                f"Workload size must be in [1, {len(ordered_ids)}]: {size}"
            )
        cohorts[size] = ordered_ids[:size]
    return cohorts


def _checkpoint_manifest(checkpoint_dir):
    checkpoint_dir = Path(checkpoint_dir)
    manifest = {}
    for path in sorted(checkpoint_dir.rglob("*")):
        if not path.is_file():
            continue
        digest = hashlib.sha256()
        with path.open("rb") as checkpoint_file:
            for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
                digest.update(chunk)
        manifest[path.relative_to(checkpoint_dir).as_posix()] = (
            digest.hexdigest()
        )
    return manifest


def checkpoint_tree_sha256(checkpoint_dir):
    digest = hashlib.sha256()
    for relative_path, file_digest in sorted(
        _checkpoint_manifest(checkpoint_dir).items()
    ):
        digest.update(relative_path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_digest.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _ordered_training_tensors(images, labels, sample_ids):
    if len(images) != len(labels) or len(labels) != len(sample_ids):
        raise ValueError("Training images, labels, and IDs must align")
    order = torch.argsort(sample_ids)
    return images[order], labels[order], sample_ids[order]


def _make_evaluation_sets(
    train_images,
    train_labels,
    train_sample_ids,
    test_images,
    test_labels,
    deleted_ids,
):
    deleted_tensor = torch.tensor(
        sorted(deleted_ids),
        dtype=train_sample_ids.dtype,
        device=train_sample_ids.device,
    )
    forget_mask = torch.isin(train_sample_ids, deleted_tensor)
    retain_mask = ~forget_mask
    if int(forget_mask.sum()) != len(deleted_ids):
        raise ValueError("Deletion cohort does not match training sample IDs")

    return {
        "test": (test_images, test_labels),
        "forget": (
            train_images[forget_mask],
            train_labels[forget_mask],
        ),
        "retain": (
            train_images[retain_mask],
            train_labels[retain_mask],
        ),
    }


def _assert_deleted_ids_absent(checkpoint_dir, deleted_ids):
    deleted = set(deleted_ids)
    checkpoint_paths = sorted(Path(checkpoint_dir).glob("shard_*/slice_*.pt"))
    if not checkpoint_paths:
        raise RuntimeError(f"No checkpoints found under {checkpoint_dir}")

    for checkpoint_path in checkpoint_paths:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        processed_ids = set(
            int(sample_id)
            for sample_id in checkpoint["processed_sample_ids"].tolist()
        )
        if deleted.intersection(processed_ids):
            raise RuntimeError(
                f"Deleted sample metadata remains in {checkpoint_path}"
            )


def run_workload(
    workload_size,
    deleted_ids,
    shards,
    metadata,
    original_models,
    baseline_checkpoint_dir,
    checkpoint_root,
    ordered_train_images,
    ordered_train_labels,
    ordered_train_sample_ids,
    test_images,
    test_labels,
    device,
    epochs=EPOCHS,
    learning_rate=LEARNING_RATE,
):
    if len(deleted_ids) != workload_size:
        raise ValueError("Workload size must equal the number of deleted IDs")
    checkpoint_root = Path(checkpoint_root)
    selective_dir = checkpoint_root / f"selective_{workload_size}"
    full_retraining_dir = checkpoint_root / f"full_retraining_{workload_size}"
    if selective_dir.exists() or full_retraining_dir.exists():
        raise FileExistsError("Workload output directories must be new")

    selectively_unlearned_models_by_shard, selective_stats = unlearn_samples(
        deleted_ids,
        shards,
        metadata,
        source_checkpoint_dir=baseline_checkpoint_dir,
        output_checkpoint_dir=selective_dir,
        epochs=epochs,
        learning_rate=learning_rate,
    )
    selectively_unlearned_models = list(original_models)
    for shard_id, model in selectively_unlearned_models_by_shard.items():
        selectively_unlearned_models[shard_id] = model

    fully_retrained_models, full_stats = full_retrain_samples(
        shards,
        deleted_ids,
        checkpoint_dir=full_retraining_dir,
        epochs=epochs,
        learning_rate=learning_rate,
    )

    _assert_deleted_ids_absent(selective_dir, deleted_ids)
    _assert_deleted_ids_absent(full_retraining_dir, deleted_ids)

    evaluation_sets = _make_evaluation_sets(
        ordered_train_images,
        ordered_train_labels,
        ordered_train_sample_ids,
        test_images,
        test_labels,
        deleted_ids,
    )
    model_evaluation = evaluate_three_models(
        original_models,
        selectively_unlearned_models,
        fully_retrained_models,
        evaluation_sets,
        device,
        batch_size=BATCH_SIZE,
    )

    locations = []
    affected_slices = {}
    for sample_id in sorted(deleted_ids):
        location = metadata[sample_id]
        shard_id = int(location["shard_id"])
        slice_id = int(location["slice_id"])
        locations.append({
            "sample_id": int(sample_id),
            "shard_id": shard_id,
            "slice_id": slice_id,
        })
        affected_slices.setdefault(shard_id, set()).add(slice_id)

    selective_runtime = selective_stats["unlearning_time"]
    full_runtime = full_stats["end_to_end_runtime"]
    full_presentations = full_stats["sample_presentations"]
    selective_presentations = selective_stats["sample_presentations"]

    return {
        "workload_size": workload_size,
        "dataset_context": {
            "original_training_sample_count": len(ordered_train_sample_ids),
            "deleted_sample_count": len(deleted_ids),
            "remaining_training_sample_count": (
                len(ordered_train_sample_ids) - len(deleted_ids)
            ),
            "percentage_deleted": (
                100.0 * len(deleted_ids) / len(ordered_train_sample_ids)
            ),
        },
        "deleted_samples": locations,
        "affected_shards": selective_stats["affected_shards"],
        "affected_slices_by_shard": {
            shard_id: sorted(slice_ids)
            for shard_id, slice_ids in sorted(affected_slices.items())
        },
        "earliest_affected_slice_by_shard": (
            selective_stats["earliest_affected_slice_by_shard"]
        ),
        "replayed_slices_by_shard": (
            selective_stats["replayed_slices_by_shard"]
        ),
        "replayed_slices": selective_stats["replayed_slices"],
        "metrics": model_evaluation,
        "efficiency": {
            "selective_unlearning_end_to_end_runtime_seconds": (
                selective_runtime
            ),
            "selective_unlearning_training_only_runtime_seconds": (
                selective_stats["replay_training_time"]
            ),
            "full_retraining_end_to_end_runtime_seconds": full_runtime,
            "full_retraining_training_only_runtime_seconds": (
                full_stats["training_only_runtime"]
            ),
            "end_to_end_runtime_speedup": (
                full_runtime / selective_runtime
                if selective_runtime > 0
                else None
            ),
            "training_only_runtime_speedup": (
                full_stats["training_only_runtime"]
                / selective_stats["replay_training_time"]
                if selective_stats["replay_training_time"] > 0
                else None
            ),
            "distinct_retained_records_replayed": (
                selective_stats["distinct_records_replayed"]
            ),
            "selective_sample_presentations": selective_presentations,
            "full_retraining_sample_presentations": full_presentations,
            "estimated_avoided_sample_work_percentage": (
                100.0 * (1.0 - selective_presentations / full_presentations)
                if full_presentations > 0
                else None
            ),
        },
        "checkpoint_hashes": {
            "baseline_source_sha256": (
                selective_stats["source_checkpoint_sha256"]
            ),
            "selective_output_sha256": checkpoint_tree_sha256(selective_dir),
            "full_retraining_output_sha256": checkpoint_tree_sha256(
                full_retraining_dir
            ),
        },
    }


def _write_report(report, report_path):
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = report_path.with_suffix(report_path.suffix + ".tmp")
    try:
        temporary_path.write_text(
            json.dumps(report, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(report_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def run_benchmark(report_path=None):
    print("Loading MNIST...")
    train_images, train_labels, sample_ids, test_loader = load_mnist()
    shards, metadata = partition_dataset(
        train_images,
        train_labels,
        sample_ids,
        num_shards=NUM_SHARDS,
        num_slices=NUM_SLICES,
        seed=PARTITION_SEED,
    )
    ordered_train_images, ordered_train_labels, ordered_train_ids = (
        _ordered_training_tensors(train_images, train_labels, sample_ids)
    )
    test_batches = list(test_loader)
    test_images = torch.cat([images for images, _ in test_batches])
    test_labels = torch.cat([labels for _, labels in test_batches])
    cohorts = build_deletion_cohorts(
        sample_ids,
        metadata,
        seed=COHORT_SEED,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else platform.processor() or "CPU"
    )

    with tempfile.TemporaryDirectory(
        prefix="modelvault-stage2-benchmark-"
    ) as temporary_root:
        temporary_root = Path(temporary_root)
        baseline_dir = temporary_root / "baseline"
        checkpoint_root = temporary_root / "workloads"
        checkpoint_root.mkdir()

        print("Training pristine baseline SISA model...")
        baseline_sisa = SISA(
            num_shards=NUM_SHARDS,
            num_slices=NUM_SLICES,
            epochs=EPOCHS,
            learning_rate=LEARNING_RATE,
            checkpoint_dir=str(baseline_dir),
        )
        original_models = baseline_sisa.train(shards)
        baseline_manifest_before = _checkpoint_manifest(baseline_dir)
        baseline_hash_before = checkpoint_tree_sha256(baseline_dir)

        workload_results = []
        for workload_size in WORKLOAD_SIZES:
            print(f"Running deletion workload: {workload_size}")
            workload_result = run_workload(
                workload_size,
                cohorts[workload_size],
                shards,
                metadata,
                original_models,
                baseline_dir,
                checkpoint_root,
                ordered_train_images,
                ordered_train_labels,
                ordered_train_ids,
                test_images,
                test_labels,
                device,
            )
            workload_results.append(workload_result)
            if _checkpoint_manifest(baseline_dir) != baseline_manifest_before:
                raise RuntimeError(
                    "Baseline checkpoints changed during a workload"
                )

        baseline_manifest_after = _checkpoint_manifest(baseline_dir)
        baseline_hash_after = checkpoint_tree_sha256(baseline_dir)
        baseline_unchanged = (
            baseline_manifest_before == baseline_manifest_after
        )
        if not baseline_unchanged:
            raise RuntimeError(
                "Baseline checkpoints changed during the benchmark"
            )

    report = {
        "format_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "MNIST",
            "original_training_sample_count": len(sample_ids),
            "test_sample_count": len(test_labels),
            "input_normalization": {
                "mean": 0.1307,
                "standard_deviation": 0.3081,
            },
        },
        "model": {
            "architecture": "MLP: 784 -> 256 -> 128 -> 10 with ReLU",
            "shards": NUM_SHARDS,
            "slices_per_shard": NUM_SLICES,
            "epochs_per_slice": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
        },
        "reproducibility": {
            "partition_seed": PARTITION_SEED,
            "deletion_cohort_seed": COHORT_SEED,
            "shard_initialization_seed": "1000 + shard_id",
            "slice_dataloader_seed": (
                "5000 + shard_id * 100 + slice_id"
            ),
            "cohorts_are_nested": True,
            "test_loader_shuffle": False,
        },
        "runtime_environment": {
            "device": str(device),
            "device_name": device_name,
            "pytorch_version": str(torch.__version__),
            "python_version": platform.python_version(),
        },
        "baseline_checkpoint_integrity": {
            "sha256_before": baseline_hash_before,
            "sha256_after": baseline_hash_after,
            "unchanged": baseline_unchanged,
        },
        "timing_boundaries": TIMING_BOUNDARIES,
        "workloads": workload_results,
        "interpretation": {
            "avoided_sample_work": (
                "An estimate based on sample presentations; it is not "
                "measured runtime."
            ),
            "forget_set_accuracy": (
                "Forget-set accuracy alone is not proof of successful "
                "unlearning."
            ),
            "machine_unlearning_claim": (
                "These are empirical comparisons, not formal proof or "
                "certification of machine unlearning."
            ),
        },
    }

    if report_path is None:
        report_path = Path(__file__).with_name("workload_benchmarks.json")
    _write_report(report, report_path)
    return report


if __name__ == "__main__":
    result = run_benchmark()
    print(
        "Saved workload results to "
        f"{Path(__file__).with_name('workload_benchmarks.json')}"
    )
    print(
        "Baseline checkpoint tree unchanged:",
        result["baseline_checkpoint_integrity"]["unchanged"],
    )
