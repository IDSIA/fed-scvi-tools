import numpy as np
import networkx as nx
import scanpy as sc
from collections import Counter
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    f1_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors


def _knn_indices(X, k):
    """Return (n, k) array of k nearest neighbor indices, excluding self."""
    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(X)
    _, indices = nbrs.kneighbors(X)
    return indices[:, 1:]


def nmi_score(adata, label_key, cluster_key="_clusters"):
    return normalized_mutual_info_score(
        adata.obs[label_key], adata.obs[cluster_key], average_method="arithmetic"
    )


def ari_score(adata, label_key, cluster_key="_clusters"):
    return adjusted_rand_score(adata.obs[label_key], adata.obs[cluster_key])


def graph_connectivity(adata, label_key, k=15):
    X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    labels = adata.obs[label_key].values
    scores = []
    for cell_type in np.unique(labels):
        idx = np.where(labels == cell_type)[0]
        k_adj = min(len(idx) - 1, k)
        if k_adj < 1:
            scores.append(1.0)
            continue
        nbrs = NearestNeighbors(n_neighbors=k_adj + 1).fit(X[idx])
        _, inds = nbrs.kneighbors(X[idx])
        G = nx.Graph()
        for i, neighbors in enumerate(inds):
            for j in neighbors[1:]:
                G.add_edge(i, j)
        lcc_size = len(max(nx.connected_components(G), key=len))
        scores.append(lcc_size / len(idx))
    return float(np.mean(scores))


def isolated_label_f1(adata, label_key, batch_key, cluster_key="_clusters"):
    """F1 score for cell types present in exactly one batch (isolated labels)."""
    labels  = adata.obs[label_key].values
    batches = adata.obs[batch_key].values
    isolated = [
        ct for ct in np.unique(labels)
        if len(np.unique(batches[labels == ct])) == 1
    ]
    if not isolated:
        return 0.0
    scores = []
    for label in isolated:
        subset = adata[adata.obs[label_key] == label]
        main_cluster  = Counter(subset.obs[cluster_key].values.tolist()).most_common(1)[0][0]
        cluster_cells = adata[adata.obs[cluster_key] == main_cluster]
        true = (cluster_cells.obs[label_key].values == label).astype(int)
        scores.append(f1_score(true, np.ones(len(true), dtype=int), zero_division=0))
    return float(np.mean(scores))


def isolated_label_silhouette(adata, label_key, batch_key):
    """Silhouette score restricted to cell types that appear in only one batch."""
    X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    labels = adata.obs[label_key].values
    batches = adata.obs[batch_key].values
    scores = []
    for label in np.unique(labels):
        idx = np.where(labels == label)[0]
        if len(np.unique(batches[idx])) > 1:
            continue  # not isolated
        indicator = (labels == label).astype(int)
        if len(np.unique(indicator)) > 1:
            scores.append(silhouette_score(X, indicator))
    return float(np.mean(scores)) if scores else 0.0


def ebm_score(adata, batch_key, k=50):
    """Entropy of batch mixing in kNN neighborhoods (higher = better batch mixing)."""
    X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    batches = adata.obs[batch_key].values
    unique_batches = np.unique(batches)
    n_batches = len(unique_batches)
    if n_batches < 2:
        return 1.0
    k = min(k, len(X) - 1)
    indices = _knn_indices(X, k)
    entropies = []
    for neighbors in indices:
        counts = np.array([np.sum(batches[neighbors] == b) for b in unique_batches], dtype=float)
        probs = counts / k
        probs = probs[probs > 0]
        entropy = -np.sum(probs * np.log(probs)) / np.log(n_batches)
        entropies.append(entropy)
    return float(np.mean(entropies))


def knn_accuracy(adata, label_key, k=15):
    """Mean per-cell-type kNN classification accuracy in the latent space."""
    X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    labels = adata.obs[label_key].values
    k = min(k, len(X) - 1)
    indices = _knn_indices(X, k)
    per_cell_acc = [np.sum(labels[neighbors] == labels[i]) / k for i, neighbors in enumerate(indices)]
    unique_labels = np.unique(labels)
    per_type_acc = [
        np.mean([per_cell_acc[i] for i in np.where(labels == l)[0]])
        for l in unique_labels
    ]
    return float(np.mean(per_type_acc))


def asw_batch(adata, batch_key):
    """1 - |mean silhouette by batch|: higher means batches are better mixed."""
    X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    labels = adata.obs[batch_key].values
    if len(np.unique(labels)) < 2:
        return 1.0
    return float(1.0 - abs(silhouette_score(X, labels)))


def asw_cell_type(adata, label_key):
    """Silhouette by cell type normalized to [0, 1]: higher means better separation."""
    X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    labels = adata.obs[label_key].values
    if len(np.unique(labels)) < 2:
        return 0.0
    return float((silhouette_score(X, labels) + 1.0) / 2.0)


def compute_all_metrics(latent_adata, label_key, batch_key, resolution=0.5, k=15):
    """
    Compute all scIB-style integration metrics on a latent-space AnnData.

    latent_adata.X must be the latent representation (cells × dims).
    Louvain clustering is run once and reused for NMI, ARI, and ILF1.
    """
    sc.pp.neighbors(latent_adata, use_rep="X", n_neighbors=k)
    sc.tl.leiden(latent_adata, resolution=resolution, random_state=42,
                 flavor="igraph", n_iterations=2, directed=False, key_added="_clusters")

    metrics = {
        "NMI":     nmi_score(latent_adata, label_key),
        "ARI":     ari_score(latent_adata, label_key),
        "GC":      graph_connectivity(latent_adata, label_key, k=k),
        "ILF1":    isolated_label_f1(latent_adata, label_key, batch_key),
        "ILS":     isolated_label_silhouette(latent_adata, label_key, batch_key),
        "EBM":     ebm_score(latent_adata, batch_key, k=k),
        "KNN_Acc": knn_accuracy(latent_adata, label_key, k=k),
        "ASW_B":   asw_batch(latent_adata, batch_key),
        "ASW_CT":  asw_cell_type(latent_adata, label_key),
    }
    del latent_adata.obs["_clusters"]
    return metrics
