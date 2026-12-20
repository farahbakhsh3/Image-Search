import numpy as np
import pytest
import tensorflow as tf

from train import build_model, normalize, split_train_validation


def test_normalize_matches_expected_channelwise_formula_without_mutating_input():
    images = np.full((2, 32, 32, 3), 127, dtype=np.uint8)
    original = images.copy()
    actual = normalize(images)
    expected = ((127.0 / 255.0) - np.array([0.4914, 0.4822, 0.4465])) / np.array(
        [0.2470, 0.2435, 0.2616]
    )
    assert actual.dtype == np.float32
    assert actual.shape == images.shape
    np.testing.assert_allclose(actual[0, 0, 0], expected, rtol=1e-6)
    np.testing.assert_array_equal(images, original)


def test_split_train_validation_is_deterministic_disjoint_and_stratified():
    images = np.arange(100 * 2).reshape(100, 2)
    labels = np.repeat(np.arange(5), 20)
    first = split_train_validation(images, labels, validation_fraction=0.2, seed=13)
    second = split_train_validation(images, labels, validation_fraction=0.2, seed=13)
    x_fit, y_fit, x_val, y_val = first
    np.testing.assert_array_equal(x_fit, second[0])
    np.testing.assert_array_equal(x_val, second[2])
    assert len(x_fit) == 80
    assert len(x_val) == 20
    assert set(y_fit) == set(y_val) == set(range(5))
    assert not set(map(tuple, x_fit)).intersection(map(tuple, x_val))


@pytest.mark.parametrize("fraction", [0, 1, -0.1, 1.1])
def test_split_rejects_invalid_validation_fraction(fraction):
    with pytest.raises(ValueError):
        split_train_validation(np.zeros((10, 2)), np.zeros(10), fraction)


def test_split_rejects_mismatched_sample_counts():
    with pytest.raises(ValueError):
        split_train_validation(np.zeros((4, 2)), np.zeros(3))


def test_dataset_split_uses_training_samples_for_validation_and_preserves_shapes():
    from train import make_datasets

    x_train = np.zeros((20, 32, 32, 3), dtype=np.uint8)
    x_train[:, :, :, 0] = np.arange(20, dtype=np.uint8)[:, None, None]
    y_train = np.repeat(np.array([[0], [1]], dtype=np.int32), 10, axis=0)
    x_test = np.full((4, 32, 32, 3), 255, dtype=np.uint8)
    y_test = np.array([[0], [1], [0], [1]], dtype=np.int32)

    train_ds, val_ds, normalized_train, normalized_test = make_datasets(
        x_train, y_train, x_test, y_test
    )
    train_count = sum(int(batch_x.shape[0]) for batch_x, _ in train_ds)
    validation_batches = list(val_ds)
    validation_count = sum(int(batch_x.shape[0]) for batch_x, _ in validation_batches)

    assert train_count == 18
    assert validation_count == 2
    assert normalized_train.shape == x_train.shape
    assert normalized_test.shape == x_test.shape
    for batch_x, targets in validation_batches:
        assert batch_x.shape[1:] == (32, 32, 3)
        assert targets["logits"].shape == (batch_x.shape[0],)
        assert targets["embedding"].shape == (batch_x.shape[0],)


def test_model_has_expected_input_outputs_and_embedding_dimension():
    model = build_model(embed_dim=64)
    assert model.input_shape == (None, 32, 32, 3)
    assert model.output["logits"].shape == (None, 10)
    assert model.output["embedding"].shape == (None, 64)
    assert model.get_layer("emb_bn").output.shape == (None, 64)
    assert model.get_layer("logits").units == 10


def test_model_can_train_with_classification_loss_and_dummy_embedding_target():
    model = build_model(embed_dim=16)
    model.compile(
        optimizer="adam",
        loss={"logits": tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)},
        metrics={"logits": ["accuracy"]},
    )
    images = np.random.default_rng(1).normal(size=(2, 32, 32, 3)).astype(np.float32)
    labels = np.array([1, 2], dtype=np.int32)
    result = model.train_on_batch(
        images, {"logits": labels, "embedding": labels}, return_dict=True
    )
    assert "loss" in result


def test_model_embedding_is_finite():
    model = build_model(embed_dim=32)
    embedder = tf.keras.Model(model.input, model.get_layer("emb_bn").output)
    embeddings = embedder(np.zeros((3, 32, 32, 3), dtype=np.float32), training=False)
    assert bool(tf.reduce_all(tf.math.is_finite(embeddings)))
    assert tuple(embeddings.shape) == (3, 32)


def test_extract_returns_l2_normalized_embeddings():
    from train import extract

    inputs = tf.keras.Input(shape=(4,))
    outputs = tf.keras.layers.Dense(3, use_bias=False, kernel_initializer="ones")(inputs)
    embedder = tf.keras.Model(inputs, outputs)
    images = np.array([[1, 0, 0, 0], [0, 2, 0, 0]], dtype=np.float32)
    embeddings = extract(embedder, images)
    assert embeddings.shape == (2, 3)
    np.testing.assert_allclose(np.linalg.norm(embeddings, axis=1), [1.0, 1.0])


def test_extract_rejects_empty_input():
    from train import extract

    inputs = tf.keras.Input(shape=(4,))
    embedder = tf.keras.Model(inputs, inputs)
    with pytest.raises(ValueError):
        extract(embedder, np.empty((0, 4), dtype=np.float32))


def test_model_uses_expected_convolutional_blocks():
    model = build_model()
    filters = [
        layer.filters for layer in model.layers
        if isinstance(layer, tf.keras.layers.Conv2D)
    ]
    assert filters == [32, 32, 64, 64, 128, 128]


def test_model_rejects_invalid_embedding_dimension():
    with pytest.raises(ValueError):
        build_model(embed_dim=0)
