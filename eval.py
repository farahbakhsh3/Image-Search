"""Evaluate class-based retrieval metrics over the complete CIFAR-10 test set."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ARTIFACTS = Path("artifacts")
K, CHUNK = 10, 1000
CLASS_NAMES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


def average_precision_at_k(rel: np.ndarray, k: int = K) -> float:
    """Mean precision at relevant ranks within the first k results."""
    rel = np.asarray(rel, dtype=bool)[:k]
    if not rel.any():
        return 0.0
    hits, precisions = 0, []
    for rank, is_relevant in enumerate(rel, start=1):
        if is_relevant:
            hits += 1
            precisions.append(hits / rank)
    return float(np.mean(precisions))


def evaluate(k: int = K, chunk_size: int = CHUNK):
    """Compute mean P@K and mAP@K without allocating the full similarity matrix."""
    train_emb = np.load(ARTIFACTS / "train_embeddings.npy", mmap_mode="r")
    test_emb = np.load(ARTIFACTS / "test_embeddings.npy", mmap_mode="r")
    train_labels = np.load(ARTIFACTS / "train_labels.npy")
    test_labels = np.load(ARTIFACTS / "test_labels.npy")
    if not 1 <= k <= len(train_emb):
        raise ValueError("k must be between 1 and the number of train embeddings")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")

    precisions, average_precisions = [], []
    for start in range(0, len(test_emb), chunk_size):
        end = min(start + chunk_size, len(test_emb))
        sims = np.asarray(test_emb[start:end]) @ np.asarray(train_emb).T
        candidate_idx = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
        rows = np.arange(candidate_idx.shape[0])[:, None]
        candidate_scores = sims[rows, candidate_idx]
        order = np.argsort(-candidate_scores, axis=1)
        top_idx = candidate_idx[rows, order]
        for local_row, indices in enumerate(top_idx):
            relevant = train_labels[indices] == test_labels[start + local_row]
            precisions.append(float(relevant.mean()))
            average_precisions.append(average_precision_at_k(relevant, k))

    return float(np.mean(precisions)), float(np.mean(average_precisions))


def save_examples(count: int = 3, k: int = K, seed: int = 42) -> list[Path]:
    """Save visual examples for randomly selected test queries."""
    import tensorflow as tf

    (train_images, _), (test_images, test_labels) = tf.keras.datasets.cifar10.load_data()
    train_labels = np.load(ARTIFACTS / "train_labels.npy")
    train_emb = np.load(ARTIFACTS / "train_embeddings.npy")
    test_emb = np.load(ARTIFACTS / "test_embeddings.npy")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(test_emb), size=min(count, len(test_emb)), replace=False)
    outputs = []
    for query_idx in chosen:
        sims = train_emb @ test_emb[query_idx]
        top_idx = np.argsort(-sims)[:k]
        fig, axes = plt.subplots(1, k + 1, figsize=(2 * (k + 1), 2.8))
        axes[0].imshow(test_images[query_idx])
        axes[0].set_title(f"Query\n{CLASS_NAMES[test_labels[query_idx, 0]]}")
        axes[0].axis("off")
        for ax, idx in zip(axes[1:], top_idx):
            ax.imshow(train_images[idx])
            ax.set_title(f"{CLASS_NAMES[train_labels[idx]]}\n{sims[idx]:.2f}", fontsize=8)
            ax.axis("off")
        fig.tight_layout()
        path = ARTIFACTS / f"eval_query_{query_idx}.png"
        fig.savefig(path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        outputs.append(path)
    return outputs


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    p_at_k, map_at_k = evaluate()
    total = len(np.load(ARTIFACTS / "test_labels.npy"))
    print(f"=== Evaluation on {total} test queries ===")
    print(f"Precision@{K}: {p_at_k:.4f}")
    print(f"mAP@{K}      : {map_at_k:.4f}")
    for path in save_examples():
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
