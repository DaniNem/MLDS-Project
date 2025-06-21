import torch
import os
import argparse
from config import DEVICE, BATCH_SIZE, NUM_WORKERS, SUPPORTED_MODELS, SUPPORTED_DATASETS
from data import get_dataset_loader
from models import get_model
from extraction import extract_features, save_features


def extract_features_for_dataset(model_name, dataset_name):
    """Extract features using the specified model and dataset."""
    print(f"Extracting features using {model_name} on {dataset_name}...")

    # Get model configuration
    if model_name not in SUPPORTED_MODELS:
        print(
            f"Model {model_name} not supported. Choose from: {list(SUPPORTED_MODELS.keys())}"
        )
        model_config = {"output_dir": f"../features/{model_name}/"}
    else:
        model_config = SUPPORTED_MODELS[model_name]
    base_output_dir = model_config["output_dir"]

    # Create dataset-specific output directory
    output_dir = os.path.join(base_output_dir, dataset_name)

    # Get model and its transform
    model_fn, transform = get_model(
        model_name=model_name, device=DEVICE, **model_config
    )

    # Process validation set
    print("Processing validation set...")
    loader = get_dataset_loader(
        dataset_name,
        transform,
        batch_size=BATCH_SIZE,
        train=False,
        num_workers=NUM_WORKERS,
    )
    feats, labs = extract_features(model_fn, loader, DEVICE)
    print(f"Extracted validation features of shape: {feats.shape}")
    print(f"Corresponding labels shape: {labs.shape}")
    save_features(f"{output_dir}/valid", feats, labs)

    # Process training set
    print("Processing training set...")
    loader = get_dataset_loader(
        dataset_name,
        transform,
        batch_size=BATCH_SIZE,
        train=True,
        num_workers=NUM_WORKERS,
    )
    feats, labs = extract_features(model_fn, loader, DEVICE)
    print(f"Extracted training features of shape: {feats.shape}")
    print(f"Corresponding labels shape: {labs.shape}")
    save_features(f"{output_dir}/train", feats, labs)


def main():
    """Main function to run feature extraction."""
    parser = argparse.ArgumentParser(
        description="Extract features from images using pretrained models"
    )
    parser.add_argument(
        "--model",
        #choices=list(SUPPORTED_MODELS.keys()),
        default="resnet18",
        help="Model to use for feature extraction",
    )
    parser.add_argument(
        "--dataset",
        choices=SUPPORTED_DATASETS,
        default="cifar10",
        help="Dataset to extract features from",
    )
    args = parser.parse_args()

    print(f"Using device: {DEVICE}")
    print(f"Selected model: {args.model}")
    print(f"Selected dataset: {args.dataset}")

    extract_features_for_dataset(args.model, args.dataset)

    print("Feature extraction completed!")


if __name__ == "__main__":
    main()
