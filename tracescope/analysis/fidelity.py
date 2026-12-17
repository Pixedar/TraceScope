"""
Neighborhood preservation: how faithful is the 3D view to the embedding space?

For every point, compare its k nearest neighbors in the original embedding
space (cosine distance) with its k nearest neighbors in the 3D projection
(Euclidean distance). The per-point score is the share of the original
neighbors that are still neighbors in 3D; the overall score is the mean.
1.0 means every neighborhood survived the projection; a random layout scores
about k / (N - 1).

This measures only what the projection changes. It says nothing about whether
the embeddings themselves capture the meaning of the texts.

    from tracescope.analysis.fidelity import neighborhood_preservation
    report = neighborhood_preservation(result.embeddings, result.projected_3d, k=10)
    report["score"], report["per_point"], report["chance"]
"""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


def _neighbor_indices(points: np.ndarray, k: int, metric: str) -> np.ndarray:
    """Indices of each point's k nearest neighbors, excluding the point itself."""
    idx = NearestNeighbors(n_neighbors=k + 1, metric=metric).fit(points).kneighbors(
        points, return_distance=False
    )
    out = np.empty((len(points), k), dtype=np.int64)
    for i, row in enumerate(idx):
        out[i] = row[row != i][:k]
    return out


def neighborhood_preservation(embeddings, projected, k: int = 10) -> dict:
    """Share of each point's k embedding-space neighbors kept in the projection.

    Args:
        embeddings: (N, D) original embedding vectors, compared by cosine distance.
        projected: (N, d) projected coordinates such as ``result.projected_3d``,
            compared by Euclidean distance.
        k: Neighborhood size (clipped to N - 1). Default 10.

    Returns:
        dict with ``score`` (mean over points, 0-1), ``per_point`` ((N,) array in
        input order), ``k`` and ``chance`` (expected score of a random layout).
    """
    X = np.asarray(embeddings, dtype=np.float64)
    Y = np.asarray(projected, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or len(X) != len(Y):
        raise ValueError("embeddings and projected must be 2-D arrays with the same number of rows")
    n = len(X)
    if n < 3:
        raise ValueError("need at least 3 points")
    k = int(max(1, min(k, n - 1)))

    high = _neighbor_indices(X, k, "cosine")
    low = _neighbor_indices(Y, k, "euclidean")
    per_point = np.array(
        [len(np.intersect1d(high[i], low[i], assume_unique=True)) / k for i in range(n)],
        dtype=np.float32,
    )
    return {
        "score": float(per_point.mean()),
        "per_point": per_point,
        "k": k,
        "chance": k / (n - 1),
    }
