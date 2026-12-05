
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def load_mnist(data_dir="./data", batch_size=128):

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform
    )

    train_images = torch.stack([
        train_dataset[i][0] for i in range(len(train_dataset))
    ])

    train_labels = train_dataset.targets.clone()

    # Stable IDs referring to original MNIST training records
    sample_ids = torch.arange(len(train_dataset))

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_images, train_labels, sample_ids, test_loader
