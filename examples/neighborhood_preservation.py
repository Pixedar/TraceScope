"""
How faithful is the 3D view? Neighborhood preservation of a saved result.

For each point: the share of its k nearest neighbors in the embedding space
(cosine) that are still among its k nearest neighbors in the 3D projection.
For comparison the script also scores a plain PCA projection to 3D and
prints the chance level.

Usage (any result saved with cache_path=... or result.save_result(...)):
    python examples/neighborhood_preservation.py cache/prm_demo_rbf
    python examples/neighborhood_preservation.py cache/prm_demo_rbf cache/swe_agent_rbf --k 10
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tracescope.analysis.fidelity import neighborhood_preservation

parser = argparse.ArgumentParser(description="Neighborhood preservation of saved TraceScope results")
parser.add_argument("paths", nargs="+", help="result base paths (without .json/.npz)")
parser.add_argument("--k", type=int, default=10, help="neighborhood size (default 10)")
args = parser.parse_args()

print(f"{'result':<28} {'N':>6} {'3D view':>8} {'PCA 3D':>8} {'chance':>7}   per point p10/p50/p90")
for path in args.paths:
    data = np.load(path + ".npz", allow_pickle=False)
    emb, proj = data["embeddings"], data["projected_3d"]
    view = neighborhood_preservation(emb, proj, k=args.k)
    normed = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    pca = neighborhood_preservation(emb, PCA(n_components=3, random_state=0).fit_transform(normed), k=args.k)
    p10, p50, p90 = np.percentile(view["per_point"], [10, 50, 90])
    print(f"{Path(path).name:<28} {len(emb):>6} {view['score']:>8.3f} {pca['score']:>8.3f} "
          f"{view['chance']:>7.3f}   {p10:.2f} / {p50:.2f} / {p90:.2f}")
