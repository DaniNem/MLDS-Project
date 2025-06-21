import os
import argparse

from sklearn.preprocessing import normalize
from clustering.config import (
    SUPPORTED_ALGORITHMS,
    OUTPUT_DIR,
    ALGORITHMS_WITH_N_CLUSTERS,
)
from clustering.algorithms import get_clustering_algorithm
from clustering.utils import (
    load_features,
    save_clustering_results,
    visualize_clusters,
    save_selected_samples,
    select_samples_from_clusters_center,
)
from clustering.evaluation import evaluate_clustering
from general_utils import print_args


def get_arg_parser():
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
        default=10,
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
    parser.add_argument(
        "--metric",
        type=str,
        choices=["euclidean", "cosine"],
        default="euclidean",
        help="Metric for distance computation",
    )
    parser.add_argument(
        "--normalize_features",
        type=bool,
        default=False,
        help="Whether to normalize features before clustering",
    )

    return parser


def main():
    args = get_arg_parser().parse_args()
    # Print all arguments
    print_args(args)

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

    if args.normalize_features:
        print("Normalizing features...")
        features = normalize(features, norm="l2")

    # Configure clustering algorithm
    clustering_args = {
        "metric": args.metric
    }

    if args.algorithm in ALGORITHMS_WITH_N_CLUSTERS:
        clustering_args["n_clusters"] = args.n_clusters
    else:
        print(
            f"Warning: n_clusters parameter not applicable to {args.algorithm}, ignoring."
        )
    if args.algorithm == "dbscan":
        #TODO
        clustering_args["min_samples"] = args.samples_from_cluster
    if args.algorithm in ["kmeans", 'gmm']:
        clustering_args.pop("metric")  # KMeans does not use a metric parameter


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

    selected_samples = select_samples_from_clusters_center(
        features, cluster_labels, cluster_centers
    )

    save_selected_samples(
        args.output_dir,
        args.model,
        args.dataset,
        args.algorithm,
        selected_samples,
        args.normalize_features,
        args.metric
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
