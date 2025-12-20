from torchvision.datasets import CIFAR10, MNIST, FashionMNIST, CIFAR100, SVHN, Food101
from torch.utils.data import DataLoader

from flowers102 import MyFlowers102, MyBalancedFlowers102
from tinyimagenet import TinyImageNet


def get_dataset_loader(
    dataset_name, transform, batch_size=128, train=False, num_workers=4,root="./data"
):
    """Create a generic data loader based on dataset name."""
    dataset_map = {
        "cifar10": CIFAR10,
        "mnist": MNIST,
        "fashion_mnist": FashionMNIST,
        'tinyimagenet': TinyImageNet,
        'flower102': MyFlowers102,
        "balanced_flower102" : MyBalancedFlowers102,
        "cifar100" : CIFAR100,
        'svhn': SVHN,
        'food101' : Food101

    }

    if dataset_name.lower() not in dataset_map:
        raise ValueError(
            f"Dataset {dataset_name} not supported. Choose from: {list(dataset_map.keys())}"
        )

    dataset_class = dataset_map[dataset_name.lower()]

    if dataset_class is  SVHN or dataset_class is Food101:
        ds = dataset_class(root=root,split="train" if train else "test", download=True,  transform=transform)
    else:
        ds = dataset_class(root=root, train=train, download=True, transform=transform)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
