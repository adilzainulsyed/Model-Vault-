
import os
import json
import time
import torch

from src.dataset import load_mnist
from src.partitioner import partition_dataset
from src.sisa import SISA
from src.unlearning import unlearn_sample
from src.retraining import full_retrain
from src.evaluation import compare_models
from src.aggregator import predict_ensemble


def main():

    print("\n========== MODELVAULT DAY 2 ==========")

    # 1. Load dataset
    print("\n[1] Loading MNIST...")

    images, labels, sample_ids, test_loader = load_mnist()

    # 2. Recreate the exact same partitions as Day 1
    print("\n[2] Creating partitions...")

    shards, metadata = partition_dataset(
        images,
        labels,
        sample_ids,
        num_shards=5,
        num_slices=5,
        seed=42
    )

    # 3. Train reproducible original SISA models
    print("\n[3] Training original SISA models...")

    sisa = SISA(
        num_shards=5,
        num_slices=5,
        epochs=2,
        learning_rate=0.001,
        checkpoint_dir="./checkpoints"
    )

    original_models = sisa.train(shards)

    # 4. Choose a sample for deletion
    sample_id = 1250

    print("\n[4] Starting selective unlearning...")

    # Preserve original model references for comparison
    original_models = list(original_models)

    updated_model, unlearning_stats = unlearn_sample(
        sample_id=sample_id,
        shards=shards,
        metadata=metadata,
        checkpoint_dir="./checkpoints",
        epochs=2,
        learning_rate=0.001
    )

    # Replace only the affected shard model
    affected_shard = unlearning_stats["shard_id"]

    unlearned_models = list(original_models)
    unlearned_models[affected_shard] = updated_model

    # 5. Full retraining baseline
    print("\n[5] Running full retraining baseline...")

    reference_models, full_retraining_time = full_retrain(
        shards,
        sample_id,
        checkpoint_dir="./checkpoints/full_retrain"
    )

    # 6. Compare results
    print("\n[6] Evaluating both approaches...")

    comparison = compare_models(
        unlearned_models,
        reference_models,
        test_loader,
        sisa.device
    )

    # 7. Compare predictions on the deleted sample itself
    deleted_image = images[sample_id].unsqueeze(0)

    _, unlearned_probability = predict_ensemble(
        unlearned_models,
        deleted_image,
        sisa.device
    )

    _, reference_probability = predict_ensemble(
        reference_models,
        deleted_image,
        sisa.device
    )

    forget_sample_difference = torch.abs(
        unlearned_probability - reference_probability
    ).mean().item()

    # 8. Calculate speedup
    selective_time = unlearning_stats["unlearning_time"]

    speedup = (
        full_retraining_time / selective_time
        if selective_time > 0 else 0
    )

    print("\n========== MODELVAULT RESULTS ==========")

    print("Deleted sample ID:", sample_id)
    print("Affected shard:", affected_shard)
    print("Affected slice:", unlearning_stats["affected_slice"])

    print("Replayed slices:", unlearning_stats["replayed_slices"])

    print(f"Selective unlearning: {selective_time:.2f}s")
    print(f"Full retraining: {full_retraining_time:.2f}s")

    print(f"Speedup: {speedup:.2f}x")

    print(
        "Deleted sample probability difference:",
        f"{forget_sample_difference:.6f}"
    )

    print(
        "Test probability difference:",
        f"{comparison['mean_probability_difference']:.6f}"
    )

    print("\nDay 2 experiment completed!")

    # Save experiment report
    os.makedirs("./experiments", exist_ok=True)

    report = {
        "deleted_sample_id": sample_id,
        "affected_shard": affected_shard,
        "affected_slice": unlearning_stats["affected_slice"],
        "replayed_slices": unlearning_stats["replayed_slices"],
        "selective_unlearning_time": selective_time,
        "full_retraining_time": full_retraining_time,
        "speedup": speedup,
        "deleted_sample_probability_difference": forget_sample_difference,
        **comparison
    }

    with open("./experiments/day2_results.json", "w") as f:
        json.dump(report, f, indent=4)

    print("\nReport saved to experiments/day2_results.json")


if __name__ == "__main__":
    main()
