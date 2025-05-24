import os
import argparse
import numpy as np
import torch
from pathlib import Path

from clustering.config import SUPPORTED_ALGORITHMS, OUTPUT_DIR, DATASET_CLASSES
from clustering.algorithms import get_clustering_algorithm
from clustering.utils import (
    load_features,
    save_clustering_results,
    visualize_clusters,
    select_samples_from_clusters,
    save_selected_samples,
)
from clustering.evaluation import evaluate_clustering


def main():
    parser = argparse.ArgumentParser(
        description="Run clustering algorithms on extracted features"
    )
    parser.add_argument(
        "--feature_path", type=str, required=True, help="Path to precomputed features"
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        required=True,
        choices=SUPPORTED_ALGORITHMS,
        help="Clustering algorithm to use",
    )
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name")
    parser.add_argument(
        "--model", type=str, required=True, help="Feature extraction model name"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=OUTPUT_DIR,
        help="Output directory for clustering results",
    )
    parser.add_argument("--visualize", action="store_true", help="Visualize clusters")
    parser.add_argument(
        "--n_clusters",
        type=int,
        default=None,
        help="Number of clusters (overrides default)",
    )
    parser.add_argument(
        "--vis_method",
        type=str,
        choices=["pca", "tsne"],
        default="pca",
        help="Visualization dimensionality reduction method",
    )
    parser.add_argument(
        "--samples_from_cluster",
        type=int,
        default=5,
        help="number of samples to select from each cluster",
    )

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load features and labels
    print(f"Loading features from {args.feature_path}...")

    # Determine paths based on directory or file
    if os.path.isdir(args.feature_path):
        features_path = os.path.join(args.feature_path, "features.pt")
        labels_path = os.path.join(args.feature_path, "labels.pt")
    else:
        features_path = args.feature_path
        labels_path = None

    features, labels, metadata = load_features(features_path)

    print(f"Loaded features with shape: {features.shape}")
    if labels is not None:
        print(f"Loaded labels with shape: {labels.shape}")

    # Configure clustering algorithm
    clustering_args = {}
    if args.n_clusters is not None:
        if args.algorithm in ["kmeans", "hierarchical", "gmm", "kmedoids"]:
            clustering_args = {"n_clusters": args.n_clusters}
        else:
            print(
                f"Warning: n_clusters parameter not applicable to {args.algorithm}, ignoring."
            )

    # Initialize the clustering algorithm
    print(f"Initializing {args.algorithm} clustering...")
    cluster_alg = get_clustering_algorithm(args.algorithm, **clustering_args)

    # After running clustering...
    print("Running clustering...")
    cluster_labels = cluster_alg.fit(features)

    # Get cluster centers
    try:
        cluster_centers = cluster_alg.get_cluster_centers()
        print(f"Retrieved {len(cluster_centers)} cluster centers")
    except (NotImplementedError, ValueError) as e:
        print(f"Could not get cluster centers: {e}")
        cluster_centers = None

    print("Selecting representative samples from clusters...")
    selected_samples = select_samples_from_clusters(
        features,
        cluster_labels,
        num_samples=args.samples_from_cluster,  # You can make this a command line argument
        selection_type="farthest",  # Or 'closest' based on your needs
    )
    save_selected_samples(
        args.output_dir, args.model, args.dataset, args.algorithm, selected_samples
    )

    # Evaluate clustering
    print("Evaluating clustering results...")
    metrics = evaluate_clustering(features, labels, cluster_labels)

    # Print metrics
    print("Clustering metrics:")
    for metric_name, value in metrics.items():
        print(f"  {metric_name}: {value:.4f}")

    # Save results
    print("Saving results...")
    # When saving results...
    save_clustering_results(
        args.output_dir,
        args.algorithm,
        args.dataset,
        args.model,
        cluster_labels,
        metrics,
        cluster_alg.config,
        centers=cluster_centers,  # Add cluster centers here
    )

    # Visualize clusters if requested
    if args.visualize:
        print(f"Visualizing clusters using {args.vis_method.upper()}...")
        output_path = os.path.join(
            args.output_dir,
            f"{args.dataset}_{args.model}_{args.algorithm}_clusters.png",
        )

        try:
            visualize_clusters(
                features,
                cluster_labels,
                output_path=output_path,
                method=args.vis_method,
            )
        except Exception as e:
            print(f"Visualization failed: {e}")
            if args.vis_method == "pca":
                print("Trying t-SNE instead...")
                visualize_clusters(
                    features, cluster_labels, output_path=output_path, method="tsne"
                )

    print(f"Clustering complete. Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
