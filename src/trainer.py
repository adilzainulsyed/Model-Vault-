
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


def train_slice(
    model,
    optimizer,
    images,
    labels,
    epochs=2,
    batch_size=128,
    seed=42
):
    if len(images) != len(labels):
        raise ValueError(
            "images and labels must contain the same number of samples"
        )

    if len(images) == 0:
        return model

    device = next(model.parameters()).device

    dataset = TensorDataset(images, labels)

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator
    )

    criterion = nn.CrossEntropyLoss()

    model.train()

    for epoch in range(epochs):

        total_loss = 0.0

        for batch_images, batch_labels in loader:

            batch_images = batch_images.to(device)
            batch_labels = batch_labels.to(device)

            optimizer.zero_grad()

            outputs = model(batch_images)

            loss = criterion(outputs, batch_labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(loader)

        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"| Loss: {average_loss:.4f}"
        )

    return model
