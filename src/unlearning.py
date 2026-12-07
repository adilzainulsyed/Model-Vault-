
import os
import time
import torch

from src.model import MLP
from src.trainer import train_slice


def unlearn_sample(
    sample_id,
    shards,
    metadata,
    checkpoint_dir="./checkpoints",
    epochs=2,
    learning_rate=0.001
):
    start_time = time.time()

    sample_id = int(sample_id)

    if sample_id not in metadata:
        raise ValueError(f"Sample ID {sample_id} not found")

    location = metadata[sample_id]

    shard_id = location["shard_id"]
    affected_slice = location["slice_id"]

    print("\n========== UNLEARNING REQUEST ==========")
    print("Sample ID:", sample_id)
    print("Affected shard:", shard_id)
    print("Affected slice:", affected_slice)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    shard = shards[shard_id]

    shard_dir = os.path.join(
        checkpoint_dir,
        f"shard_{shard_id}"
    )

    # Restore checkpoint immediately before affected slice
    if affected_slice > 0:

        previous_checkpoint = os.path.join(
            shard_dir,
            f"slice_{affected_slice - 1}.pt"
        )

        checkpoint = torch.load(
            previous_checkpoint,
            map_location=device,
            weights_only=True
        )

        model = MLP().to(device)

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        print("Restored:", previous_checkpoint)

    else:

        # No previous slice exists; initialize a fresh shard model
        torch.manual_seed(1000 + shard_id)

        model = MLP().to(device)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate
        )

        print("Initialized fresh model for Slice 0")

    # Replay affected slice and all subsequent slices
    for slice_id in range(affected_slice, len(shard)):

        slice_data = shard[slice_id]

        ids = slice_data["sample_ids"]

        # Exclude the requested sample
        keep_mask = ids != sample_id

        retained_images = slice_data["images"][keep_mask]
        retained_labels = slice_data["labels"][keep_mask]
        retained_ids = ids[keep_mask]

        print(
            f"\nReplaying Shard {shard_id}, "
            f"Slice {slice_id}"
        )

        # Use the same seed as original training
        model = train_slice(
            model,
            optimizer,
            retained_images,
            retained_labels,
            epochs=epochs,
            seed=5000 + shard_id * 100 + slice_id
        )

        # Rebuild processed sample history
        processed_ids = []

        for previous_slice in shard[:slice_id + 1]:

            previous_ids = previous_slice["sample_ids"]

            processed_ids.extend([
                int(x) for x in previous_ids.tolist()
                if int(x) != sample_id
            ])

        checkpoint_path = os.path.join(
            shard_dir,
            f"slice_{slice_id}.pt"
        )

        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "shard_id": shard_id,
            "slice_id": slice_id,
            "processed_sample_ids": torch.tensor(
                processed_ids,
                dtype=torch.long
            ),
            "config": {
                "epochs": epochs,
                "learning_rate": learning_rate,
                "batch_size": 128
            },
            "deleted_sample_ids": [sample_id]
        }, checkpoint_path)

        print("Updated checkpoint:", checkpoint_path)

    elapsed = time.time() - start_time

    print("\n========== UNLEARNING COMPLETE ==========")
    print("Affected shard:", shard_id)
    print("Replayed slices:", len(shard) - affected_slice)
    print(f"Unlearning time: {elapsed:.2f}s")

    return model, {
        "sample_id": sample_id,
        "shard_id": shard_id,
        "affected_slice": affected_slice,
        "replayed_slices": len(shard) - affected_slice,
        "unlearning_time": elapsed
    }
