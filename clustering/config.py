# Configuration settings for clustering algorithms
KMEANS_CONFIG = {"random_state": 42, "n_init": "auto"}

DBSCAN_CONFIG = {"eps": 0.8, "min_samples": 5}

HIERARCHICAL_CONFIG = {
    "linkage": "ward",  # Options: ward, complete, average, single
}

GMM_CONFIG = {
    #"n_components": 10,
    "random_state": 42,
    "covariance_type": "full",  # Options: full, tied, diag, spherical
}

AFFINITY_PROPAGATION_CONFIG = {
    "damping": 0.5,
    "max_iter": 200,
    "convergence_iter": 15,
    "random_state": 42,
}

KMEDOIDS_CONFIG = {"method": "fasterpam", "random_state": 42}


HDBSCAN_CONFIG = {
    "min_cluster_size": 100,
    "min_samples": 10,
    "metric": "euclidean",
    "cluster_selection_method": "eom",  # 'eom' is more robust than 'leaf'
}

CORSET_CONFIG = {
    "metric": "euclidean",
}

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
    "hdbscan",
    "kcenter"
]

ALGORITHMS_WITH_N_CLUSTERS = ["kmeans", "hierarchical", "gmm", "kmedoids", "kcenter"]
# Output directory for results
OUTPUT_DIR = "../clustering_results/"
