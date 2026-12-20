"""Run a cosine-similarity search for one CIFAR-10 test image."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from train import normalize

ARTIFACTS = Path("artifacts")
CLASS_NAMES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


def search(query_idx: int | None = None, k: int = 10):
    """Return query index, nearest train indices, and cosine scores."""
    train_emb = np.load(ARTIFACTS / "train_embeddings.npy")
    test_images, test_labels = tf.keras.datasets.cifar10.load_data()[1]
    test_labels = test_labels.reshape(-1)
    if query_idx is None:
        query_idx = int(np.random.default_rng().integers(0, len(test_images)))
    if not 0 <= query_idx < len(test_images):
        raise IndexError(f"query_idx must be in [0, {len(test_images) - 1}]")
    if not 1 <= k <= len(train_emb):
        raise ValueError(f"k must be between 1 and {len(train_emb)}")

    embedder = tf.keras.models.load_model(ARTIFACTS / "embedder.keras")
    query = normalize(test_images[query_idx : query_idx + 1])
    q_emb = embedder(query, training=False).numpy()
    q_emb /= np.maximum(np.linalg.norm(q_emb, axis=1, keepdims=True), 1e-12)
    sims = train_emb @ q_emb[0]
    top_k = np.argsort(-sims)[:k]
    return query_idx, top_k, sims[top_k]


def save_visualization(query_idx: int, top_k: np.ndarray, scores: np.ndarray) -> Path:
    """Save the query and its nearest training images in a visual grid."""
    (x_train, _), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    train_labels = np.load(ARTIFACTS / "train_labels.npy")
    y_test = y_test.reshape(-1)
    fig, axes = plt.subplots(3, 4, figsize=(12, 8))
    flat_axes = list(axes.flat)
    query_ax = flat_axes[0]
    query_ax.imshow(x_test[query_idx])
    query_ax.set_title(f"QUERY\\n{CLASS_NAMES[y_test[query_idx]]}", fontsize=9)
    query_ax.axis("off")
    for ax, idx, score in zip(flat_axes[1:], top_k, scores):
        ax.imshow(x_train[idx])
        ax.set_title(f"{CLASS_NAMES[train_labels[idx]]}\\ncos={score:.3f}", fontsize=9)
        ax.axis("off")
    for ax in flat_axes[len(top_k) + 1:]:
        ax.axis("off")
    fig.suptitle(f"Top-{len(top_k)} cosine-similarity results", fontsize=12)
    fig.tight_layout()
    output = ARTIFACTS / f"search_query_{query_idx}.png"
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-idx", type=int, default=None)
    parser.add_argument("-k", type=int, default=10)
    args = parser.parse_args()
    query_idx, top_k, scores = search(args.query_idx, args.k)
    train_labels = np.load(ARTIFACTS / "train_labels.npy")
    test_labels = np.load(ARTIFACTS / "test_labels.npy")
    hits = int(np.sum(train_labels[top_k] == test_labels[query_idx]))
    output = save_visualization(query_idx, top_k, scores)
    print(f"Query index: {query_idx} ({CLASS_NAMES[test_labels[query_idx]]})")
    print(f"P@{args.k} = {hits / args.k:.4f}")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
