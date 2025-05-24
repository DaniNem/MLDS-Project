# Configuration settings for clustering algorithms
KMEANS_CONFIG = {"n_clusters": 10, "random_state": 42, "n_init": "auto"}

DBSCAN_CONFIG = {"eps": 0.5, "min_samples": 5}

HIERARCHICAL_CONFIG = {
    "n_clusters": 10,
    "linkage": "ward",  # Options: ward, complete, average, single
}

GMM_CONFIG = {
    "n_components": 10,
    "random_state": 42,
    "covariance_type": "full",  # Options: full, tied, diag, spherical
}

AFFINITY_PROPAGATION_CONFIG = {
    "damping": 0.5,
    "max_iter": 200,
    "convergence_iter": 15,
    "random_state": 42,
}

KMEDOIDS_CONFIG = {"n_clusters": 10, "method": "alternate", "random_state": 42}

# Dataset classes mapping
DATASET_CLASSES = {"cifar10": 10, "mnist": 10, "fashion_mnist": 10}

# Supported clustering algorithms
SUPPORTED_ALGORITHMS = [
    "kmeans",
    "dbscan",
    "hierarchical",
    "gmm",
    "affinity_propagation",
    "kmedoids",
]

# Output directory for results
OUTPUT_DIR = "../clustering_results/"
