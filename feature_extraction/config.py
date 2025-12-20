import torch

# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data configuration
BATCH_SIZE = 4#128
NUM_WORKERS = 4

# Supported models
SUPPORTED_MODELS = {
    "resnet18": {"output_dir": "../features/resnet18_imagenet/"},
    "resnet101": {"output_dir": "../features/resnet101_imagenet/"},
    "openclip_vit_b_32": {
        "inner_model_name": "ViT-B-32",
        "pretrain": "laion400m_e32",
        "output_dir": "../features/openclip_ViT-B-32_laion400m_e32/",
    },
    "openclip_vit_b_16": {
        "inner_model_name": "ViT-B-16",
        "pretrain": "laion400m_e32",
        "output_dir": "../features/openclip_ViT-B-16_laion400m_e32/",
    },
    "openclip_vit-H14": {
        "inner_model_name": "ViT-H-14-quickgelu",
        "pretrain": "dfn5b",
        "output_dir": "../features/openclip_ViT-H-14_dfn5b/",
    },
    "vit_base_patch16_224": {
        "output_dir": "../features/vit_base_patch16_224_imagenet/"
    },
}

# Supported datasets
SUPPORTED_DATASETS = ["cifar10", "mnist", "fashion_mnist", 'tinyimagenet', 'flower102', "cifar100", "svhn","balanced_flower102", 'food101']
