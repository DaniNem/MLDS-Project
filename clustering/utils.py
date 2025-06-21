import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import torch
import json


def load_features(feature_path):
    """
    Load pre-computed features.

    Parameters:
        feature_path: Path to features file

    Returns:
        features: Feature matrix
        labels: True labels (if available)
        metadata: Additional metadata (if available)
    """
    if feature_path.endswith(".pt") or feature_path.endswith(".pth"):
        data = torch.load(feature_path)
        if isinstance(data, dict):
            features = data.get("features", data)
            labels = data.get("labels", None)
            metadata = data.get("metadata", {})
        else:
            features = data
            labels = None
            metadata = {}

        # Convert tensors to numpy
        if isinstance(features, torch.Tensor):
            features = features.cpu().numpy()
        if isinstance(labels, torch.Tensor):
            labels = labels.cpu().numpy()

    elif feature_path.endswith(".npy"):
        features = np.load(feature_path)
        labels = None
        metadata = {}
    else:
        raise ValueError(f"Unsupported file format: {feature_path}")

    return features, labels, metadata


def numpy_to_python_type(obj):
    """Convert numpy types to standard Python types for JSON serialization."""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: numpy_to_python_type(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [numpy_to_python_type(item) for item in obj]
    return obj


def save_selected_samples(
    output_dir, model, dataset, algorithm, selected_samples, is_normalized, metric
):
    selected_samples_path = os.path.join(
        output_dir,
        f"{dataset}_{model}_{algorithm}_{len(selected_samples)}_selected_samples{'_normalized_features' if is_normalized else ''}_{metric}.pt",
    )

    torch.save(selected_samples, selected_samples_path)

    print(f"Selected samples saved to {selected_samples_path}")


def save_clustering_results(
    output_dir,
    algorithm_name,
    dataset_name,
    model_name,
    labels,
    metrics,
    config,
    centers=None,
):
    """Save clustering results."""
    os.makedirs(output_dir, exist_ok=True)

    # Create unique identifier
    result_id = f"{dataset_name}_{model_name}_{algorithm_name}"

    # Save cluster assignments
    np.save(os.path.join(output_dir, f"{result_id}_labels.npy"), labels)

    # Save cluster centers if available
    if centers is not None:
        np.save(os.path.join(output_dir, f"{result_id}_centers.npy"), centers)

    # Save metrics and configuration
    results = {
        "dataset": dataset_name,
        "model": model_name,
        "algorithm": algorithm_name,
        "config": config,
        "metrics": metrics,
        "has_centers": centers is not None,
    }

    # Convert numpy types to standard Python types
    results = numpy_to_python_type(results)

    with open(os.path.join(output_dir, f"{result_id}_results.json"), "w") as f:
        json.dump(results, f, indent=4)


def visualize_clusters(
    features, labels, output_path=None, method="pca", n_components=2, figsize=(10, 8)
):
    """Visualize clusters using dimensionality reduction."""
    # Apply dimensionality reduction
    if method.lower() == "pca":
        reducer = PCA(n_components=n_components)
    elif method.lower() == "tsne":
        reducer = TSNE(n_components=n_components)
    else:
        raise ValueError(f"Unsupported method: {method}. Use 'pca' or 'tsne'")

    # Handle DBSCAN noise points (label -1)
    mask = labels != -1
    features_reduced = reducer.fit_transform(features[mask])
    labels_masked = labels[mask]

    # Create visualization
    plt.figure(figsize=figsize)

    unique_labels = np.unique(labels_masked)
    n_clusters = len(unique_labels)
    colors = plt.cm.rainbow(np.linspace(0, 1, n_clusters))

    for i, label in enumerate(unique_labels):
        idx = labels_masked == label
        plt.scatter(
            features_reduced[idx, 0],
            features_reduced[idx, 1],
            s=30,
            color=colors[i],
            label=f"Cluster {label}",
            alpha=0.7,
        )

    plt.title(f"Cluster Visualization using {method.upper()}")
    plt.legend()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")

    plt.show()


def select_samples_from_clusters_center(features, cluster_labels, cluster_centers):
    selected_indices = []
    for cluster_id in range(len(cluster_centers)):
        cluster_indices = (cluster_labels == cluster_id).nonzero()[0]
        cluster_images = features[cluster_indices]
        center = cluster_centers[cluster_id][None]  # .unsqueeze(0)
        distances = np.linalg.norm(cluster_images - center, axis=1)
        selected_indices.append(cluster_indices[distances.argmin().item()].item())
    return selected_indices


def select_samples_from_clusters(
    features,
    cluster_labels,
    num_samples=5,
    selection_type="farthest",
    metadata=None,
    metric="euclidean",
):
    """
    Select representative samples from each cluster based on their distances.

    Parameters:
    -----------
    features : numpy.ndarray
        Feature vectors of all samples
    cluster_labels : numpy.ndarray
        Cluster assignments for each sample
    num_samples : int
        Number of samples to select from each cluster
    selection_type : str
        'farthest' - select samples maximally distant from each other
        'closest' - select samples minimally distant from each other
    metadata : list or numpy.ndarray, optional
        Metadata for each sample
    metric: str
     [‘cityblock’, ‘cosine’, ‘euclidean’, ‘l1’, ‘l2’, ‘manhattan’]
    Returns:
    --------
    dict
        Dictionary mapping cluster indices to selected sample information
    """
    raise NotImplemented()
    import numpy as np
    from sklearn.metrics.pairwise import pairwise_distances

    unique_clusters = np.unique(cluster_labels)
    selected_samples = {}

    for cluster_idx in unique_clusters:
        # Get indices of samples in this cluster
        cluster_indices = np.where(cluster_labels == cluster_idx)[0]
        cluster_size = len(cluster_indices)

        # If cluster has fewer samples than requested, select all
        if cluster_size <= num_samples:
            selected_indices = cluster_indices
        else:
            # Get features for samples in this cluster
            cluster_features = features[cluster_indices]

            # Calculate pairwise distances between samples in this cluster
            distances = pairwise_distances(cluster_features, metric=metric)

            if selection_type == "farthest":
                # Initialize with the two farthest points
                i, j = np.unravel_index(np.argmax(distances), distances.shape)
                selected = [i, j]

                # Incrementally add points that are farthest from the currently selected set
                while len(selected) < num_samples:
                    # Find point with maximum minimum distance to any selected point
                    max_min_dist = -1
                    next_idx = -1
                    for i in range(cluster_size):
                        if i in selected:
                            continue
                        min_dist = min(distances[i, j] for j in selected)
                        if min_dist > max_min_dist:
                            max_min_dist = min_dist
                            next_idx = i

                    if next_idx == -1:
                        break
                    selected.append(next_idx)

                selected_indices = cluster_indices[selected]

            elif selection_type == "closest":
                # Find the medoid (point with minimum sum of distances to all others)
                sum_distances = distances.sum(axis=1)
                medoid_idx = np.argmin(sum_distances)

                # Sort points by distance to the medoid
                sorted_indices = np.argsort(distances[medoid_idx])
                selected = sorted_indices[:num_samples]
                selected_indices = cluster_indices[selected]

        # Store results
        result = {"indices": selected_indices.tolist()}
        if metadata is not None:
            result["metadata"] = [metadata[i] for i in selected_indices]

        selected_samples[int(cluster_idx)] = result

    return selected_samples
