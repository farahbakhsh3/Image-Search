"""Run a cosine-similarity search for one CIFAR-10 test image."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from retrieval import cosine_top_k
from train import normalize

ARTIFACTS = Path("artifacts")
CLASS_NAMES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


def search(query_idx: int | None = None, k: int = 10):
    """Return query index, nearest train indices, and cosine scores."""
    train_emb = np.load(ARTIFACTS / "train_embeddings.npy")
    test_images, _ = tf.keras.datasets.cifar10.load_data()[1]
    if query_idx is None:
        query_idx = int(np.random.default_rng().integers(0, len(test_images)))
    if not 0 <= query_idx < len(test_images):
        raise IndexError(f"query_idx must be in [0, {len(test_images) - 1}]")

    embedder = tf.keras.models.load_model(ARTIFACTS / "embedder.keras")
    query = normalize(test_images[query_idx : query_idx + 1])
    query_embedding = embedder(query, training=False).numpy()
    top_indices, top_scores = cosine_top_k(query_embedding, train_emb, k)
    return query_idx, top_indices, top_scores


def save_visualization(query_idx: int, top_k: np.ndarray, scores: np.ndarray) -> Path:
    """Save the query and its nearest training images in a visual grid."""
    (x_train, _), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    train_labels = np.load(ARTIFACTS / "train_labels.npy")
    y_test = y_test.reshape(-1)
    if len(top_k) != len(scores) or len(top_k) < 1:
        raise ValueError("top_k and scores must have the same non-zero length")
    displayed_indices = top_k[:11]
    displayed_scores = scores[:11]
    columns = 4
    rows = int(np.ceil((len(displayed_indices) + 1) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(12, 3 * rows))
    flat_axes = np.atleast_1d(axes).ravel().tolist()
    flat_axes[0].imshow(x_test[query_idx])
    flat_axes[0].set_title(f"QUERY\\n{CLASS_NAMES[y_test[query_idx]]}", fontsize=9)
    flat_axes[0].axis("off")
    for ax, idx, score in zip(flat_axes[1:], displayed_indices, displayed_scores):
        ax.imshow(x_train[idx])
        ax.set_title(f"{CLASS_NAMES[train_labels[idx]]}\\ncos={score:.3f}", fontsize=9)
        ax.axis("off")
    for ax in flat_axes[len(displayed_indices) + 1 :]:
        ax.axis("off")
    suffix = (
        f" (showing first {len(displayed_indices)})"
        if len(top_k) > len(displayed_indices)
        else ""
    )
    fig.suptitle(f"Top-{len(top_k)} cosine-similarity results{suffix}", fontsize=12)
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
