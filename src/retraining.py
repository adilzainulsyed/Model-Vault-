from collections.abc import Iterable
from numbers import Integral
from pathlib import Path
import time

import torch

from src.sisa import SISA


def _normalize_deleted_ids(sample_ids):
    if isinstance(sample_ids, bool):
        raise TypeError("Deleted sample IDs must be integers")
    if isinstance(sample_ids, Integral):
        requested = [int(sample_ids)]
    else:
        if isinstance(sample_ids, (str, bytes)) or not isinstance(
            sample_ids, Iterable
        ):
            raise TypeError("sample_ids must be an integer or iterable")
        requested = list(sample_ids)

    if not requested:
        raise ValueError("At least one sample ID is required")

    normalized = []
    for sample_id in requested:
        if isinstance(sample_id, bool) or not isinstance(sample_id, Integral):
            raise TypeError("Deleted sample IDs must be integers")
        if sample_id < 0:
            raise ValueError("Deleted sample IDs must be non-negative")
        normalized.append(int(sample_id))

    if len(set(normalized)) != len(normalized):
        raise ValueError("Deleted sample IDs must be unique")
    return set(normalized)


def remove_samples_from_shards(shards, sample_ids):
    deleted_ids = _normalize_deleted_ids(sample_ids)
    found_ids = set()
    updated_shards = []

    for shard in shards:
        updated_shard = []
        for slice_data in shard:
            ids = slice_data["sample_ids"]
            found_ids.update(int(sample_id) for sample_id in ids.tolist())
            keep_mask = ~ids.new_tensor(
                [int(sample_id) in deleted_ids for sample_id in ids.tolist()],
                dtype=torch.bool,
            )
            updated_shard.append({
                "images": slice_data["images"][keep_mask],
                "labels": slice_data["labels"][keep_mask],
                "sample_ids": ids[keep_mask],
            })
        updated_shards.append(updated_shard)

    missing_ids = deleted_ids - found_ids
    if missing_ids:
        raise ValueError(
            "Deleted sample IDs were not found in the training partition: "
            f"{sorted(missing_ids)}"
        )
    return updated_shards


def remove_sample_from_shards(shards, sample_id):
    """Compatibility wrapper for callers deleting one sample."""
    return remove_samples_from_shards(shards, [sample_id])


def full_retrain_samples(
    shards,
    sample_ids,
    checkpoint_dir,
    epochs=2,
    learning_rate=0.001,
):
    """Independently retrain all shards after removing a deletion cohort.

    The checkpoint directory must be new so this run cannot inherit stale
    checkpoints from another workload.
    """
    checkpoint_path = Path(checkpoint_dir).expanduser()
    if checkpoint_path.exists():
        raise FileExistsError(
            f"Full-retraining output directory already exists: "
            f"{checkpoint_path}"
        )

    start_time = time.perf_counter()
    deleted_ids = _normalize_deleted_ids(sample_ids)
    clean_shards = remove_samples_from_shards(shards, deleted_ids)
    reference_sisa = SISA(
        num_shards=len(clean_shards),
        num_slices=len(clean_shards[0]),
        epochs=epochs,
        learning_rate=learning_rate,
        checkpoint_dir=str(checkpoint_path),
    )
    reference_models = reference_sisa.train(clean_shards)
    end_to_end_runtime = time.perf_counter() - start_time

    retained_record_count = sum(
        len(slice_data["sample_ids"])
        for shard in clean_shards
        for slice_data in shard
    )
    stats = {
        "deleted_sample_ids": sorted(deleted_ids),
        "retained_record_count": retained_record_count,
        "sample_presentations": retained_record_count * epochs,
        "training_only_runtime": reference_sisa.training_time,
        "end_to_end_runtime": end_to_end_runtime,
    }
    return reference_models, stats


def full_retrain(
    shards,
    sample_id,
    checkpoint_dir="./checkpoints/full_retrain",
    epochs=2,
    learning_rate=0.001,
):
    """Backward-compatible single-sample / batch retraining entry point."""
    start_time = time.perf_counter()
    deleted_ids = _normalize_deleted_ids(sample_id)
    clean_shards = remove_samples_from_shards(shards, deleted_ids)
    reference_sisa = SISA(
        num_shards=len(clean_shards),
        num_slices=len(clean_shards[0]),
        epochs=epochs,
        learning_rate=learning_rate,
        checkpoint_dir=checkpoint_dir,
    )
    reference_models = reference_sisa.train(clean_shards)
    return reference_models, time.perf_counter() - start_time
