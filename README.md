# CIFAR-10 Image Retrieval

A content-based image retrieval (CBIR) baseline for CIFAR-10. A compact CNN is trained from scratch for classification; its 128-dimensional penultimate representation is used for cosine-similarity retrieval.

## Pipeline

1. Split the official CIFAR-10 training set into model-training and validation subsets (stratified, deterministic).
2. Train a three-block CNN using augmentation on the training subset only.
3. Select checkpoints and early-stop using the validation subset; the official test set is not used for model selection.
4. Extract L2-normalized embeddings for the full training gallery and the untouched test queries.
5. Retrieve nearest gallery images using cosine similarity.
6. Evaluate class-based Precision@10 and truncated mAP@10 over all test queries in memory-bounded chunks.

## Requirements

- Python 3.10+
- TensorFlow 2.15+
- NumPy 1.24+
- Matplotlib 3.7+

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

Check whether TensorFlow can access a GPU in the current environment:

```bash
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

GPU support depends on TensorFlow, OS, CUDA, and cuDNN compatibility; package installation alone does not guarantee GPU execution.

## Run

```bash
python train.py
python search.py
python search.py --query-idx 25 --k 10
python eval.py
python -m pytest -q
```

The first training run downloads CIFAR-10 through Keras. Run training before search or evaluation. Evaluation uses chunked matrix multiplication and top-k partitioning instead of allocating the full 10,000 x 50,000 similarity matrix.

## Model and preprocessing

- Input: 32 x 32 RGB images.
- Normalization: channel-wise CIFAR-10 mean [0.4914, 0.4822, 0.4465] and standard deviation [0.2470, 0.2435, 0.2616].
- CNN: two Conv2D-BatchNorm-ReLU layers per block, with 32, 64, and 128 filters, followed by max pooling.
- Embedding: 128 dimensions, batch-normalized and extracted before classifier dropout.
- Classifier: 10 logits trained with sparse categorical cross-entropy from logits.
- Optimizer: Adam (1e-3), with early stopping and reduce-on-plateau callbacks.

The retrieval representation is the output of the `emb_bn` layer. Classification dropout is not part of the retrieval representation.

## Metrics

Relevance is defined by matching CIFAR-10 class labels. Precision@10 is the fraction of the ten retrieved images sharing the query label, averaged over all test queries.

mAP@10 uses the implementation specified for this project: for each query, it averages precision values at relevant ranks among the first ten results, then averages across queries. This is a truncated AP variant and should not be compared directly with implementations that divide by the total number of relevant gallery items.

These are class-based proxy metrics; same-class images are not necessarily visually interchangeable. Run `python eval.py` to obtain measured values for the exact trained checkpoint. No performance values are claimed before a real run.

## Tests

The test suite covers preprocessing, deterministic stratified splitting, model I/O shapes, embedding inference, cosine ranking, metric edge cases, invalid inputs, and chunk-size invariance. Tests use synthetic data and do not download CIFAR-10 or run full training.

GitHub Actions runs the suite on Python 3.10 and 3.11.

## Artifacts

Generated files are written to `artifacts/` and excluded from version control:

- `best_model.keras`, `embedder.keras`
- `train_embeddings.npy`, `test_embeddings.npy`
- `train_labels.npy`, `test_labels.npy`
- Search and evaluation PNG visualizations

## License

GNU General Public License v3.0. See LICENSE.
