import numpy as np
import pytest

import eval as evaluation


def test_evaluate_loads_artifacts_and_uses_chunked_retrieval(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "ARTIFACTS", tmp_path)
    np.save(tmp_path / "train_embeddings.npy", np.array(
        [[1, 0], [0.8, 0.2], [0.7, 0.3], [0, 1]], dtype=np.float32
    ))
    np.save(tmp_path / "test_embeddings.npy", np.array(
        [[1, 0], [0, 1]], dtype=np.float32
    ))
    np.save(tmp_path / "train_labels.npy", np.array([0, 1, 0, 1]))
    np.save(tmp_path / "test_labels.npy", np.array([0, 1]))

    precision, mean_ap = evaluation.evaluate(k=2, chunk_size=1)
    assert precision == pytest.approx(0.75)
    assert mean_ap == pytest.approx(1.0)
