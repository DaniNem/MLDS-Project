import os
import argparse
import torch.optim as optim
from torchvision.datasets import CIFAR10, MNIST, FashionMNIST, SVHN, CIFAR100
from torch.utils.data import DataLoader, TensorDataset, Subset
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import random
import numpy as np

from flowers102 import MyFlowers102, MyBalancedFlowers102
from general_utils import print_args
from tinyimagenet import TinyImageNet


def set_seed(seed):
    """Set seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # for multi-GPU
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class CNNClassifier(nn.Module):
    def __init__(self, input_channels=3, num_classes=10, dropout_rate=0.25, image_input_size=32):
        super(CNNClassifier, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 6, kernel_size=3, padding=1),
            nn.LeakyReLU(negative_slope=0.01),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout(dropout_rate),
            nn.Conv2d(6, 12, kernel_size=3, padding=1),
            nn.LeakyReLU(negative_slope=0.01),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout(dropout_rate),
            nn.Conv2d(12, 32, kernel_size=3, padding=1),
            nn.LeakyReLU(negative_slope=0.01),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout(dropout_rate),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.LeakyReLU(negative_slope=0.01),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout(dropout_rate),
        )

        # We'll infer the flattened size by passing a dummy input through the features block
        self._dummy_input = torch.zeros(
            1, input_channels, image_input_size, image_input_size
        )  # Adjust input size as needed
        with torch.no_grad():
            out = self.features(self._dummy_input)
            self.flattened_size = out.view(1, -1).size(1)

        self.classifier = nn.Linear(self.flattened_size, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


def get_random_balanced_subset(train_dataset, samples_per_class):
    # Randomly sample X instances from each class
    targets = np.array(train_dataset.targets)
    all_indices = []

    # Get unique classes
    unique_classes = set(train_dataset.targets)

    # For each class, randomly select samples_per_class samples
    for class_idx in unique_classes:
        class_indices = np.where(targets == class_idx)[0]

        # If there are fewer samples than requested, take all of them
        if len(class_indices) <= samples_per_class:
            selected_indices = class_indices
        else:
            selected_indices = np.random.choice(
                class_indices, size=samples_per_class, replace=False
            )

        all_indices.extend(selected_indices)
    print(f"Randomly selected {samples_per_class} samples per class")
    return all_indices


def get_random_subset(train_dataset, random_subset_size):
    # Randomly sample X instances from each class
    targets = np.array(train_dataset.targets)
    # Get unique classes

    all_indices = np.random.choice(
        np.arange(len(targets)),
        size=random_subset_size,
        replace=False,
    )
    print(
        f"Randomly selected {random_subset_size} from the dataset"
    )
    return all_indices


def get_train_valid_loaders(dataset_name, indices_path, all_indices=None, transform=None, random_subset_size=None):
    if isinstance(transform, dict):
        train_transform = transform['train']
        valid_transform = transform['val']
    else:
        train_transform = transform
        valid_transform = transform
    if dataset_name.lower() == "cifar10":
        train_dataset = CIFAR10(
            root="./feature_extraction/data", train=True, transform=train_transform
        )
        valid_dataset = CIFAR10(
            root="./feature_extraction/data", train=False, transform=valid_transform
        )
    elif dataset_name.lower() == "cifar100":
        train_dataset = CIFAR100(
            root="./feature_extraction/data", train=True, transform=train_transform
        )
        valid_dataset = CIFAR100(
            root="./feature_extraction/data", train=False, transform=valid_transform
        )
    elif dataset_name.lower() == "tinyimagenet":
        train_dataset = TinyImageNet(
            root="./feature_extraction/data", train=True, transform=train_transform
        )
        valid_dataset = TinyImageNet(
            root="./feature_extraction/data", train=False, transform=valid_transform
        )
    elif dataset_name.lower() == "flower102":
        train_dataset = MyFlowers102(
            root="./feature_extraction/data",train=True, transform=train_transform
        )
        valid_dataset = MyFlowers102(
            root="./feature_extraction/data", train=False, transform=valid_transform
        )
    elif dataset_name.lower() == 'balanced_flower102':
        train_dataset = MyBalancedFlowers102(
            root="./feature_extraction/data", train=True, transform=train_transform
        )
        valid_dataset = MyBalancedFlowers102(
            root="./feature_extraction/data", train=False, transform=valid_transform
        )
    elif dataset_name.lower() == "svhn":
        train_dataset = SVHN(
            root="./feature_extraction/data", split="train", transform=train_transform
        )
        valid_dataset = SVHN(
            root="./feature_extraction/data", split="test", transform=valid_transform
        )
    else:
        raise ValueError(f"Dataset {dataset_name} is not supported")
    if not indices_path is None:
        all_indices = torch.load(indices_path, weights_only=True)
    elif all_indices is None:
        print("No JSON path provided, using random balanced subset")
        all_indices = get_random_subset(train_dataset, random_subset_size=random_subset_size)
        #all_indices = get_random_balanced_subset(train_dataset, samples_per_class=100)
    else:
        print(f"Using provided indices from all_indices")
    # Remove duplicates and sort
    all_indices = sorted(list(set(all_indices)))

    train_dataset = Subset(train_dataset, all_indices)
    print(f"number of training samples: {len(train_dataset)}")
    print(f"number of validation samples: {len(valid_dataset)}")
    return train_dataset, valid_dataset


def main():
    parser = argparse.ArgumentParser(
        description="Train a simple classifier on extracted features"
    )
    parser.add_argument(
        "--dataset_name", type=str, default="cifar10", help="dataset name"
    )
    parser.add_argument(
        "--indices_path", type=str, required=False, default=None, help="dataset name"
    )
    parser.add_argument(
        "--random_subset_size", type=int, required=False, default=None, help="random subset size"
    )
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./output",
        help="Output directory for trained model",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility"
    )
    args = parser.parse_args()
    # Print all arguments
    print_args(args)
    # Set seed for reproducibility
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Normalize to [0, 1] → then normalize to [-1, 1] with mean=0.5, std=0.5
    transform = T.Compose(
        [
            T.ToTensor(),  # Converts PIL image to [C, H, W] tensor and scales pixel values to [0, 1]
            T.Normalize(
                mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)
            ),  # Now values range from [-1, 1]
        ]
    )

    # Load features
    train_dataset, valid_dataset = get_train_valid_loaders(
        dataset_name=args.dataset_name, indices_path=args.indices_path, transform=transform, random_subset_size=args.random_subset_size
    )
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4
    )
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, num_workers=4)

    # Create model
    image_input_size = valid_dataset[0][0].shape[-1]
    num_classes = len(valid_dataset.classes)
    model = CNNClassifier(
        input_channels=3, num_classes=num_classes, dropout_rate=0.25, image_input_size=image_input_size
    ).to(device)

    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    best_val_acc = 0.0
    # Training loop
    for epoch in range(args.epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_loss = running_loss / len(train_loader.dataset)
        train_acc = correct / total

        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for inputs, labels in valid_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_loss = val_loss / len(valid_loader.dataset)
        val_acc = val_correct / val_total
        best_val_acc = max(best_val_acc, val_acc)
        print(
            f"Epoch {epoch + 1}/{args.epochs} - "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
        )

    print(f"Best validation accuracy: {best_val_acc:.4f}")
    # Save the trained model
    # torch.save(
    #     model.state_dict(), os.path.join(args.output_dir, "simple_classifier.pth")
    # )
    # print(f'Model saved to {os.path.join(args.output_dir, "simple_classifier.pth")}')
    #


if __name__ == "__main__":
    main()
