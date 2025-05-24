import numpy as np
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering, AffinityPropagation
from sklearn.mixture import GaussianMixture

# from sklearn_extra.cluster import KMedoids

from clustering.config import (
    KMEANS_CONFIG,
    DBSCAN_CONFIG,
    HIERARCHICAL_CONFIG,
    GMM_CONFIG,
    AFFINITY_PROPAGATION_CONFIG,
    KMEDOIDS_CONFIG,
)


class ClusteringAlgorithm:
    """Base class for all clustering algorithms."""

    def __init__(self, **kwargs):
        self.model = None
        self.labels_ = None
        self.config = {}
        self.features = None

    def fit(self, features):
        """Fit the model to features."""
        self.features = features
        self.model.fit(features)
        self.labels_ = self.model.labels_
        return self.labels_

    def predict(self, features):
        """Predict clusters for new data."""
        return self.model.predict(features)

    def get_cluster_centers(self):
        """Get cluster centers if available."""
        raise NotImplementedError(
            "This clustering algorithm doesn't provide cluster centers."
        )


class KMeansClustering(ClusteringAlgorithm):
    """K-Means clustering."""

    def __init__(self, **kwargs):
        super().__init__()
        self.config = {**KMEANS_CONFIG, **kwargs}
        self.model = KMeans(**self.config)

    def get_cluster_centers(self):
        """Get cluster centers."""
        if hasattr(self.model, "cluster_centers_"):
            return self.model.cluster_centers_
        return super().get_cluster_centers()


class DBSCANClustering(ClusteringAlgorithm):
    """DBSCAN clustering."""

    def __init__(self, **kwargs):
        super().__init__()
        self.config = {**DBSCAN_CONFIG, **kwargs}
        self.model = DBSCAN(**self.config)

    def get_cluster_centers(self):
        """Compute mean of points in each cluster as centers."""
        if self.features is None or self.labels_ is None:
            raise ValueError("Model must be fitted before getting cluster centers")

        # Exclude noise points (label -1)
        unique_labels = np.unique(self.labels_)
        unique_labels = unique_labels[unique_labels != -1]

        centers = []
        for label in unique_labels:
            mask = self.labels_ == label
            center = np.mean(self.features[mask], axis=0)
            centers.append(center)

        return np.array(centers)


class HierarchicalClustering(ClusteringAlgorithm):
    """Hierarchical clustering."""

    def __init__(self, **kwargs):
        super().__init__()
        self.config = {**HIERARCHICAL_CONFIG, **kwargs}
        self.model = AgglomerativeClustering(**self.config)

    def predict(self, features):
        """AgglomerativeClustering doesn't support predict."""
        raise NotImplementedError(
            "Hierarchical clustering does not support prediction on new samples."
        )

    def get_cluster_centers(self):
        """Compute mean of points in each cluster as centers."""
        if self.features is None or self.labels_ is None:
            raise ValueError("Model must be fitted before getting cluster centers")

        unique_labels = np.unique(self.labels_)
        centers = []

        for label in unique_labels:
            mask = self.labels_ == label
            center = np.mean(self.features[mask], axis=0)
            centers.append(center)

        return np.array(centers)


class GaussianMixtureModel(ClusteringAlgorithm):
    """Gaussian Mixture Model clustering."""

    def __init__(self, **kwargs):
        super().__init__()
        self.config = {**GMM_CONFIG, **kwargs}
        self.model = GaussianMixture(**self.config)

    def fit(self, features):
        """Fit GMM to features."""
        self.features = features
        self.model.fit(features)
        self.labels_ = self.model.predict(features)
        return self.labels_

    def get_cluster_centers(self):
        """Get cluster centers (means of Gaussian components)."""
        if hasattr(self.model, "means_"):
            return self.model.means_
        return super().get_cluster_centers()


class AffinityPropagationClustering(ClusteringAlgorithm):
    """Affinity Propagation clustering."""

    def __init__(self, **kwargs):
        super().__init__()
        self.config = {**AFFINITY_PROPAGATION_CONFIG, **kwargs}
        self.model = AffinityPropagation(**self.config)

    def get_cluster_centers(self):
        """Get cluster centers (exemplars)."""
        if hasattr(self.model, "cluster_centers_"):
            return self.model.cluster_centers_
        elif (
            hasattr(self.model, "cluster_centers_indices_")
            and self.features is not None
        ):
            return self.features[self.model.cluster_centers_indices_]
        return super().get_cluster_centers()


# class KMedoidsClustering(ClusteringAlgorithm):
#     """K-Medoids clustering."""
#     def __init__(self, **kwargs):
#         super().__init__()
#         self.config = {**KMEDOIDS_CONFIG, **kwargs}
#         self.model = KMedoids(**self.config)
#
#     def get_cluster_centers(self):
#         """Get cluster centers (medoids)."""
#         if hasattr(self.model, 'cluster_centers_'):
#             return self.model.cluster_centers_
#         return super().get_cluster_centers()


def get_clustering_algorithm(algorithm_name, **kwargs):
    """Get clustering algorithm by name."""
    algorithm_map = {
        "kmeans": KMeansClustering,
        "dbscan": DBSCANClustering,
        "hierarchical": HierarchicalClustering,
        "gmm": GaussianMixtureModel,
        "affinity_propagation": AffinityPropagationClustering,
        #'kmedoids': KMedoidsClustering
    }

    if algorithm_name.lower() not in algorithm_map:
        raise ValueError(
            f"Algorithm {algorithm_name} not supported. Choose from: {list(algorithm_map.keys())}"
        )

    return algorithm_map[algorithm_name.lower()](**kwargs)
