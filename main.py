
import os
import json
import time
import torch
torch.manual_seed(42)

from src.dataset import load_mnist
from src.partitioner import partition_dataset
from src.sisa import SISA
from src.aggregator import evaluate_ensemble
from src.partitioner import partition_dataset, validate_partitions

def main():

    print("\n========== MODELVAULT ==========")

    start_time = time.time()

    # 1. Load dataset
    print("\n[1] Loading MNIST...")

    images, labels, sample_ids, test_loader = load_mnist()

    print("Training samples:", len(images))

    # 2. Partition dataset
    print("\n[2] Creating shards and slices...")

    shards, metadata = partition_dataset(
        images,
        labels,
        sample_ids,
        num_shards=5,
        num_slices=5
    )

    print("Shards:", len(shards))
    print("Slices per shard:", len(shards[0]))

    # 3. Save partition metadata
    os.makedirs("./checkpoints", exist_ok=True)

    with open("./checkpoints/partition_metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)

    # 4. Validate partitions
    validate_partitions(shards, sample_ids)

    # 5. Initialize SISA
    print("\n[3] Initializing SISA...")

    sisa = SISA(
        num_shards=5,
        num_slices=5,
        epochs=2,
        learning_rate=0.001
    )

    # 6. Train all shard models
    print("\n[4] Training shard models...")

    models = sisa.train(shards)

    # 7. Evaluate aggregated model
    print("\n[5] Evaluating ensemble...")

    accuracy = evaluate_ensemble(
        models,
        test_loader,
        sisa.device
    )

    total_time = time.time() - start_time

    print("\n========== MODELVAULT RESULTS ==========")
    print("Dataset: MNIST")
    print("Number of shards:", len(shards))
    print("Slices per shard:", len(shards[0]))
    print("Total checkpoints:", len(shards) * len(shards[0]))
    print(f"Test accuracy: {accuracy:.2f}%")
    print(f"Total runtime: {total_time:.2f} seconds")

    print("\nSISA training completed successfully!")


if __name__ == "__main__":
    main()
