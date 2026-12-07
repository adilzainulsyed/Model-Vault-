
import copy
import time

from src.sisa import SISA


def remove_sample_from_shards(shards, sample_id):

    updated_shards = []

    for shard in shards:

        updated_shard = []

        for slice_data in shard:

            ids = slice_data["sample_ids"]
            keep_mask = ids != sample_id

            updated_shard.append({
                "images": slice_data["images"][keep_mask],
                "labels": slice_data["labels"][keep_mask],
                "sample_ids": ids[keep_mask]
            })

        updated_shards.append(updated_shard)

    return updated_shards


def full_retrain(
    shards,
    sample_id,
    checkpoint_dir="./checkpoints/full_retrain"
):

    start_time = time.time()

    print("\n========== FULL RETRAINING ==========")

    # Remove target sample from the complete training history
    clean_shards = remove_sample_from_shards(
        shards,
        sample_id
    )

    # Train all five shard models from scratch
    reference_sisa = SISA(
        num_shards=len(clean_shards),
        num_slices=len(clean_shards[0]),
        epochs=2,
        learning_rate=0.001,
        checkpoint_dir=checkpoint_dir
    )

    reference_models = reference_sisa.train(clean_shards)

    elapsed = time.time() - start_time

    print(f"\nFull retraining time: {elapsed:.2f}s")

    return reference_models, elapsed
