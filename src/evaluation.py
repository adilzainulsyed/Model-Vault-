import torch
import torch.nn.functional as F

from src.aggregator import predict_ensemble


def evaluate_ensemble_predictions(
    models,
    images,
    labels,
    device,
    batch_size=128,
):
    """Evaluate an ordered tensor set and return metrics and probabilities."""
    if len(images) != len(labels):
        raise ValueError("images and labels must contain the same samples")
    if len(images) == 0:
        raise ValueError("Cannot evaluate an empty sample set")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    all_probabilities = []
    correct = 0
    loss_sum = 0.0
    count = len(images)

    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        batch_images = images[start:stop]
        batch_labels = labels[start:stop].to(device)
        predictions, probabilities = predict_ensemble(
            models,
            batch_images,
            device,
        )

        correct += (predictions == batch_labels).sum().item()
        log_probabilities = probabilities.clamp_min(
            torch.finfo(probabilities.dtype).tiny
        ).log()
        loss_sum += F.nll_loss(
            log_probabilities,
            batch_labels,
            reduction="sum",
        ).item()
        all_probabilities.append(probabilities.detach().cpu())

    probabilities = torch.cat(all_probabilities, dim=0)
    return {
        "accuracy_percent": 100.0 * correct / count,
        "mean_cross_entropy_loss": loss_sum / count,
        "sample_count": count,
    }, probabilities


def _compare_evaluations(
    first_metrics,
    first_probabilities,
    second_metrics,
    second_probabilities,
):
    if first_probabilities.shape != second_probabilities.shape:
        raise ValueError("Compared models must use the same ordered examples")

    difference = torch.abs(first_probabilities - second_probabilities)
    agreement = (
        first_probabilities.argmax(dim=1)
        == second_probabilities.argmax(dim=1)
    ).float().mean().item()

    return {
        "prediction_agreement_percent": 100.0 * agreement,
        "mean_absolute_probability_difference": difference.mean().item(),
        "maximum_absolute_probability_difference": difference.max().item(),
        "accuracy_difference_percentage_points": (
            first_metrics["accuracy_percent"]
            - second_metrics["accuracy_percent"]
        ),
        "loss_difference": (
            first_metrics["mean_cross_entropy_loss"]
            - second_metrics["mean_cross_entropy_loss"]
        ),
    }


def evaluate_three_models(
    original_models,
    selectively_unlearned_models,
    fully_retrained_models,
    evaluation_sets,
    device,
    batch_size=128,
):
    """Evaluate three model sets and every pair on identical ordered inputs."""
    models_by_name = {
        "original": original_models,
        "selectively_unlearned": selectively_unlearned_models,
        "fully_retrained": fully_retrained_models,
    }
    results = {
        "metrics_by_model": {},
        "pairwise_comparisons": {},
    }
    probabilities_by_model = {}

    for model_name, models in models_by_name.items():
        results["metrics_by_model"][model_name] = {}
        probabilities_by_model[model_name] = {}
        for set_name, (images, labels) in evaluation_sets.items():
            metrics, probabilities = evaluate_ensemble_predictions(
                models,
                images,
                labels,
                device,
                batch_size=batch_size,
            )
            results["metrics_by_model"][model_name][set_name] = metrics
            probabilities_by_model[model_name][set_name] = probabilities

    pairs = (
        ("original", "selectively_unlearned"),
        ("original", "fully_retrained"),
        ("selectively_unlearned", "fully_retrained"),
    )
    for first_name, second_name in pairs:
        pair_name = f"{first_name}_vs_{second_name}"
        results["pairwise_comparisons"][pair_name] = {}
        for set_name in evaluation_sets:
            results["pairwise_comparisons"][pair_name][set_name] = (
                _compare_evaluations(
                    results["metrics_by_model"][first_name][set_name],
                    probabilities_by_model[first_name][set_name],
                    results["metrics_by_model"][second_name][set_name],
                    probabilities_by_model[second_name][set_name],
                )
            )

    return results


def compare_models(
    unlearned_models,
    reference_models,
    test_loader,
    device,
):
    """Retain the original comparison API for existing callers."""
    print("\n========== MODEL COMPARISON ==========")
    print("\nEvaluating unlearned model...")

    batches = list(test_loader)
    if not batches:
        raise ValueError("Cannot compare models on an empty test loader")
    images = torch.cat([batch_images for batch_images, _ in batches])
    labels = torch.cat([batch_labels for _, batch_labels in batches])

    unlearned_metrics, unlearned_probabilities = (
        evaluate_ensemble_predictions(
            unlearned_models,
            images,
            labels,
            device,
        )
    )
    print("\nEvaluating full retraining reference...")
    reference_metrics, reference_probabilities = (
        evaluate_ensemble_predictions(
            reference_models,
            images,
            labels,
            device,
        )
    )

    difference = torch.abs(
        unlearned_probabilities - reference_probabilities
    ).mean().item()

    print("\n========== COMPARISON RESULTS ==========")
    print(f"Unlearned accuracy: {unlearned_metrics['accuracy_percent']:.2f}%")
    print(f"Reference accuracy: {reference_metrics['accuracy_percent']:.2f}%")
    print(f"Mean probability difference: {difference:.6f}")

    return {
        "unlearned_accuracy": unlearned_metrics["accuracy_percent"],
        "reference_accuracy": reference_metrics["accuracy_percent"],
        "mean_probability_difference": difference,
    }
