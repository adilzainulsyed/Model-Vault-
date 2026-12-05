
import torch


def partition_dataset(
    images,
    labels,
    sample_ids,
    num_shards=5,
    num_slices=5,
    seed=42
):
    generator = torch.Generator().manual_seed(seed)

    total_samples = len(images)

    # Randomly shuffle indices
    indices = torch.randperm(
        total_samples,
        generator=generator
    )

    # Divide shuffled indices into independent shards
    shard_indices = torch.tensor_split(indices, num_shards)

    shards = []
    metadata = {}

    for shard_id, shard in enumerate(shard_indices):

        # Divide each shard into sequential slices
        slice_indices = torch.tensor_split(shard, num_slices)

        shard_data = []

        for slice_id, slice_idx in enumerate(slice_indices):

            slice_images = images[slice_idx]
            slice_labels = labels[slice_idx]
            slice_ids = sample_ids[slice_idx]

            shard_data.append({
                "images": slice_images,
                "labels": slice_labels,
                "sample_ids": slice_ids
            })

            # Map every original sample ID to its location
            for sample_id in slice_ids.tolist():
                metadata[int(sample_id)] = {
                    "shard_id": shard_id,
                    "slice_id": slice_id
                }

        shards.append(shard_data)

    return shards, metadata


def validate_partitions(shards, original_sample_ids):

    original_ids = set(original_sample_ids.tolist())
    partitioned_ids = []

    for shard in shards:
        for slice_data in shard:
            partitioned_ids.extend(
                slice_data["sample_ids"].tolist()
            )

    partitioned_set = set(partitioned_ids)

    assert len(partitioned_ids) == len(original_ids), \
        "Some samples are missing or duplicated!"

    assert len(partitioned_set) == len(partitioned_ids), \
        "Duplicate sample IDs detected!"

    assert partitioned_set == original_ids, \
        "Partitioned IDs do not match original IDs!"

    print("Partition validation successful!")
