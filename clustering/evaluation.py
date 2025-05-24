import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)


def evaluate_clustering(features, labels_true, labels_pred):
    """
    Evaluate clustering with various metrics.

    Parameters:
        features: Feature matrix
        labels_true: Ground truth labels
        labels_pred: Predicted cluster labels

    Returns:
        Dictionary of evaluation metrics
    """
    # Handle samples not assigned to clusters (e.g., noise in DBSCAN)
    mask = labels_pred != -1
    if np.sum(mask) == 0:
        return {
            "adjusted_rand_score": 0,
            "normalized_mutual_info": 0,
            "silhouette_score": 0,
            "davies_bouldin_score": float("inf"),
            "calinski_harabasz_score": 0,
        }

    metrics = {}

    # External metrics (require ground truth)
    if labels_true is not None:
        metrics["adjusted_rand_score"] = adjusted_rand_score(
            labels_true[mask], labels_pred[mask]
        )
        metrics["normalized_mutual_info"] = normalized_mutual_info_score(
            labels_true[mask], labels_pred[mask]
        )

    # Internal metrics (don't require ground truth)
    try:
        unique_labels = set(labels_pred[mask])
        if len(unique_labels) > 1:  # Silhouette requires at least 2 clusters
            metrics["silhouette_score"] = silhouette_score(
                features[mask], labels_pred[mask]
            )
            metrics["davies_bouldin_score"] = davies_bouldin_score(
                features[mask], labels_pred[mask]
            )
            metrics["calinski_harabasz_score"] = calinski_harabasz_score(
                features[mask], labels_pred[mask]
            )
    except Exception as e:
        print(f"Error computing internal metrics: {e}")
        metrics["silhouette_score"] = 0
        metrics["davies_bouldin_score"] = float("inf")
        metrics["calinski_harabasz_score"] = 0

    return metrics
