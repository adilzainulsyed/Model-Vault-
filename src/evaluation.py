
import torch

from src.aggregator import predict_ensemble, evaluate_ensemble


def compare_models(
    unlearned_models,
    reference_models,
    test_loader,
    device
):

    print("\n========== MODEL COMPARISON ==========")

    print("\nEvaluating unlearned model...")

    unlearned_accuracy = evaluate_ensemble(
        unlearned_models,
        test_loader,
        device
    )

    print("\nEvaluating full retraining reference...")

    reference_accuracy = evaluate_ensemble(
        reference_models,
        test_loader,
        device
    )

    # Compare probability distributions on test samples
    total_difference = 0.0
    total_samples = 0

    for images, _ in test_loader:

        _, unlearned_probs = predict_ensemble(
            unlearned_models,
            images,
            device
        )

        _, reference_probs = predict_ensemble(
            reference_models,
            images,
            device
        )

        difference = torch.abs(
            unlearned_probs - reference_probs
        ).sum().item()

        total_difference += difference
        total_samples += images.size(0)

    mean_absolute_difference = (
        total_difference / (total_samples * 10)
    )

    print("\n========== COMPARISON RESULTS ==========")

    print(
        f"Unlearned accuracy: "
        f"{unlearned_accuracy:.2f}%"
    )

    print(
        f"Reference accuracy: "
        f"{reference_accuracy:.2f}%"
    )

    print(
        f"Mean probability difference: "
        f"{mean_absolute_difference:.6f}"
    )

    return {
        "unlearned_accuracy": unlearned_accuracy,
        "reference_accuracy": reference_accuracy,
        "mean_probability_difference": mean_absolute_difference
    }
