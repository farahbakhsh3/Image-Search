"""Train a CIFAR-10 CNN and export normalized retrieval embeddings."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

SEED, EMBED_DIM, BATCH_SIZE, EPOCHS = 42, 128, 128, 40
ARTIFACTS = Path("artifacts")
MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)


def set_seed(seed: int = SEED) -> None:
    """Set Python, NumPy, and TensorFlow random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def load_cifar10():
    """Load CIFAR-10 using the Keras dataset loader."""
    return tf.keras.datasets.cifar10.load_data()


def normalize(images: np.ndarray) -> np.ndarray:
    """Apply the canonical CIFAR-10 channel-wise normalization."""
    images = images.astype(np.float32) / 255.0
    return (images - MEAN) / STD


def make_datasets(x_train, y_train, x_test, y_test):
    """Build augmented training and clean validation datasets."""
    x_train_n, x_test_n = normalize(x_train), normalize(x_test)
    augment = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=SEED),
            layers.RandomTranslation(0.1, 0.1, seed=SEED + 1),
        ],
        name="train_augmentation",
    )

    def targets(images, labels):
        labels = tf.cast(tf.squeeze(labels, axis=-1), tf.int32)
        return images, {"logits": labels, "embedding": labels}

    train_ds = tf.data.Dataset.from_tensor_slices((x_train_n, y_train))
    train_ds = train_ds.shuffle(10_000, seed=SEED, reshuffle_each_iteration=True)
    train_ds = train_ds.batch(BATCH_SIZE)
    train_ds = train_ds.map(
        lambda x, y: targets(augment(x, training=True), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).prefetch(tf.data.AUTOTUNE)

    val_ds = tf.data.Dataset.from_tensor_slices((x_test_n, y_test))
    val_ds = val_ds.batch(BATCH_SIZE).map(targets).prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds, x_train_n, x_test_n


def build_model(embed_dim: int = EMBED_DIM) -> tf.keras.Model:
    """Create the two-output CNN; embeddings are taken before dropout."""
    inputs = layers.Input(shape=(32, 32, 3), name="image")
    x = inputs
    for filters in (32, 64, 128):
        for _ in range(2):
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)
        x = layers.MaxPooling2D(pool_size=2)(x)

    x = layers.GlobalAveragePooling2D()(x)
    embedding = layers.Dense(embed_dim, name="embedding")(x)
    embedding = layers.BatchNormalization(name="emb_bn")(embedding)
    logits = layers.Dense(10, name="logits")(layers.Dropout(0.3)(embedding))
    return models.Model(
        inputs, {"logits": logits, "embedding": embedding}, name="cifar_cnn"
    )


def extract(embed_model: tf.keras.Model, images: np.ndarray) -> np.ndarray:
    """Extract embeddings in batches and L2-normalize each row."""
    dataset = tf.data.Dataset.from_tensor_slices(images).batch(BATCH_SIZE)
    vectors = [embed_model(batch, training=False).numpy() for batch in dataset]
    embeddings = np.concatenate(vectors, axis=0).astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.maximum(norms, 1e-12)


def train() -> None:
    """Train the classifier and export model, labels, and retrieval vectors."""
    set_seed()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (x_train, y_train), (x_test, y_test) = load_cifar10()
    train_ds, val_ds, x_train_n, x_test_n = make_datasets(
        x_train, y_train, x_test, y_test
    )

    model = build_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss={"logits": tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)},
        metrics={"logits": [tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")]},
    )
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            ARTIFACTS / "best_model.keras",
            monitor="val_logits_accuracy",
            mode="max",
            save_best_only=True,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_logits_accuracy",
            mode="max",
            patience=8,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_logits_accuracy",
            mode="max",
            factor=0.5,
            patience=4,
            min_lr=1e-6,
        ),
    ]
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)

    # The final retrieval representation is Dense embedding followed by emb_bn.
    embed_model = models.Model(
        model.input, model.get_layer("emb_bn").output, name="embedder"
    )
    embed_model.save(ARTIFACTS / "embedder.keras")
    train_embeddings = extract(embed_model, x_train_n)
    test_embeddings = extract(embed_model, x_test_n)

    np.save(ARTIFACTS / "train_embeddings.npy", train_embeddings)
    np.save(ARTIFACTS / "test_embeddings.npy", test_embeddings)
    np.save(ARTIFACTS / "train_labels.npy", y_train.reshape(-1).astype(np.int32))
    np.save(ARTIFACTS / "test_labels.npy", y_test.reshape(-1).astype(np.int32))
    print("Saved embeddings to artifacts/")
    print(f"  train: {train_embeddings.shape}, test: {test_embeddings.shape}")


if __name__ == "__main__":
    train()
