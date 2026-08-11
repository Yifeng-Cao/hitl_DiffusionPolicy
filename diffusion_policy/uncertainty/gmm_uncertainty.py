"""
GMM-based uncertainty estimation from vector fields.

Implements the uncertainty metric from the paper:
    Uncertainty(V) = D(V) + α * Var_g(V)

where:
- D(V): divergence between GMM modes (inter-mode variance)
- Var_g(V): weighted variance within modes (intra-mode variance)
- α: weighting coefficient (default 0.1)
"""

import numpy as np
from sklearn.mixture import GaussianMixture
from typing import List, Tuple


def fit_best_gmm(vectors: np.ndarray,
                 mode_candidates: List[int] = [1, 2, 3, 4, 5],
                 random_state: int = 42) -> GaussianMixture:
    """
    Fit multiple GMMs with different numbers of modes and select the best via BIC.

    Args:
        vectors: [N, 3] array of 3D vectors
        mode_candidates: list of candidate mode numbers to try
        random_state: random seed for reproducibility

    Returns:
        best_gmm: fitted GaussianMixture object with optimal number of modes
    """
    best_bic = np.inf
    best_gmm = None

    for n_modes in mode_candidates:
        gmm = GaussianMixture(
            n_components=n_modes,
            covariance_type='full',
            random_state=random_state,
            max_iter=100,
            n_init=10
        )
        try:
            gmm.fit(vectors)
            bic = gmm.bic(vectors)

            if bic < best_bic:
                best_bic = bic
                best_gmm = gmm
        except Exception as e:
            # GMM fitting can fail for some mode numbers (e.g., singular covariance)
            continue

    if best_gmm is None:
        # Fallback to single mode if all fittings failed
        best_gmm = GaussianMixture(n_components=1, random_state=random_state)
        best_gmm.fit(vectors)

    return best_gmm


def compute_divergence(gmm: GaussianMixture) -> float:
    """
    Compute inter-mode divergence D(V).

    D(V) = Σ_i w_i * ||μ_i - μ_mean||

    where:
    - w_i: weight of mode i
    - μ_i: mean of mode i
    - μ_mean: weighted mean of all modes

    Args:
        gmm: fitted GaussianMixture object

    Returns:
        divergence: scalar divergence value
    """
    weights = gmm.weights_  # [n_modes]
    means = gmm.means_      # [n_modes, 3]

    # Compute weighted mean of all modes
    mean_of_means = np.average(means, axis=0, weights=weights)  # [3]

    # Compute weighted sum of distances from mean
    divergence = 0.0
    for i in range(len(weights)):
        distance = np.linalg.norm(means[i] - mean_of_means)
        divergence += weights[i] * distance

    return divergence


def compute_weighted_variance(gmm: GaussianMixture, vectors: np.ndarray) -> float:
    """
    Compute intra-mode weighted variance Var_g(V).

    Var_g(V) = Σ_i w_i * Var(vectors assigned to mode i)

    Args:
        gmm: fitted GaussianMixture object
        vectors: [N, 3] array of 3D vectors

    Returns:
        weighted_variance: scalar variance value
    """
    # Predict mode assignments for each vector
    labels = gmm.predict(vectors)  # [N]
    n_modes = gmm.n_components

    weighted_var = 0.0
    for i in range(n_modes):
        # Get vectors assigned to mode i
        mode_vectors = vectors[labels == i]

        if len(mode_vectors) == 0:
            continue

        # Compute variance of vectors in this mode
        # Variance = mean of squared distances from mode mean
        mode_mean = gmm.means_[i]  # [3]
        distances_sq = np.sum((mode_vectors - mode_mean) ** 2, axis=1)
        mode_variance = np.mean(distances_sq)

        # Weight by mode probability
        weighted_var += gmm.weights_[i] * mode_variance

    return weighted_var


def compute_uncertainty(vectors: np.ndarray,
                       alpha: float = 0.1,
                       mode_candidates: List[int] = [1, 2, 3, 4, 5],
                       random_state: int = 42) -> Tuple[float, GaussianMixture]:
    """
    Compute uncertainty from a vector field using GMM-based metric.

    Uncertainty(V) = D(V) + α * Var_g(V)

    Args:
        vectors: [N, 3] array of 3D vectors from denoising network
        alpha: weighting coefficient for intra-mode variance (default 0.1)
        mode_candidates: list of candidate GMM mode numbers
        random_state: random seed

    Returns:
        uncertainty: scalar uncertainty value
        gmm: fitted GaussianMixture object (for debugging/visualization)
    """
    # Fit best GMM
    gmm = fit_best_gmm(vectors, mode_candidates, random_state)

    # Compute divergence (inter-mode)
    divergence = compute_divergence(gmm)

    # Compute weighted variance (intra-mode)
    weighted_var = compute_weighted_variance(gmm, vectors)

    # Combine into final uncertainty metric
    uncertainty = divergence + alpha * weighted_var

    return uncertainty, gmm
