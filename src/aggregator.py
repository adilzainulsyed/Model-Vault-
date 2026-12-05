
import torch
import torch.nn.functional as F


def predict_ensemble(models, images, device):

    all_probabilities = []

    for model in models:

        model.eval()

        with torch.no_grad():

            images = images.to(device)

            logits = model(images)

            probabilities = F.softmax(logits, dim=1)

            all_probabilities.append(probabilities)

    # Shape: [number_of_models, batch_size, number_of_classes]
    stacked = torch.stack(all_probabilities)

    # Average predictions from all shard models
    averaged_probabilities = stacked.mean(dim=0)

    predictions = averaged_probabilities.argmax(dim=1)

    return predictions, averaged_probabilities


def evaluate_ensemble(models, test_loader, device):

    correct = 0
    total = 0

    for images, labels in test_loader:

        predictions, _ = predict_ensemble(
            models,
            images,
            device
        )

        labels = labels.to(device)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    accuracy = 100 * correct / total

    print(f"Test Accuracy: {accuracy:.2f}%")

    return accuracy
