import os
import argparse
import torch.optim as optim
from torchvision.datasets import CIFAR10, MNIST, FashionMNIST
from torch.utils.data import DataLoader, TensorDataset, Subset
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T


class CNNClassifier(nn.Module):
    def __init__(self, input_channels=3, num_classes=10, dropout_rate=0.25):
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
            1, input_channels, 32, 32
        )  # Adjust input size as needed
        with torch.no_grad():
            out = self.features(self._dummy_input)
            self.flattened_size = out.view(1, -1).size(1)

        self.classifier = nn.Linear(self.flattened_size, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


def get_train_valid_loaders(dataset_name, json_path, transform=None):
    if dataset_name.lower() == "cifar10":
        train_dataset = CIFAR10(
            root="./feature_extraction/data", train=True, transform=transform
        )
        valid_dataset = CIFAR10(
            root="./feature_extraction/data", train=False, transform=transform
        )
    with open(json_path, "r") as f:
        selected_data = json.load(f)
    all_indices = []
    for cluster_id, cluster_data in selected_data.items():
        all_indices.extend(cluster_data["indices"])

    # Remove duplicates and sort
    all_indices = sorted(list(set(all_indices)))

    train_dataset = Subset(train_dataset, all_indices)
    return train_dataset, valid_dataset


def main():
    parser = argparse.ArgumentParser(
        description="Train a simple classifier on extracted features"
    )
    parser.add_argument(
        "--dataset_name", type=str, default="cifar10", help="dataset name"
    )
    parser.add_argument("--json_path", type=str, required=True, help="dataset name")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./output",
        help="Output directory for trained model",
    )

    args = parser.parse_args()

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
        dataset_name=args.dataset_name, json_path=args.json_path, transform=transform
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size)

    # Create model
    num_classes = len(valid_dataset.classes)
    model = CNNClassifier(
        input_channels=3, num_classes=num_classes, dropout_rate=0.25
    ).to(device)

    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr)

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

        print(
            f"Epoch {epoch + 1}/{args.epochs} - "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
        )

    # Save the trained model
    torch.save(
        model.state_dict(), os.path.join(args.output_dir, "simple_classifier.pth")
    )
    print(f'Model saved to {os.path.join(args.output_dir, "simple_classifier.pth")}')


if __name__ == "__main__":
    main()
