# CIFAR-10 Image Retrieval

A content-based image retrieval (CBIR) baseline for CIFAR-10. A compact CNN is trained from scratch for classification; its 128-dimensional penultimate representation is used for cosine-similarity retrieval.

## Pipeline

1. Train a three-block CNN on CIFAR-10 with training-only horizontal flips and translations.
2. Extract the final embedding (Dense projection followed by batch normalization) for clean train and test images.
3. L2-normalize embeddings and retrieve nearest training images using cosine similarity.
4. Evaluate class-based Precision@10 and mAP@10 over all 10,000 test queries in memory-bounded chunks.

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
```

Check whether TensorFlow can access a GPU in the current environment:

```bash
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

GPU support depends on TensorFlow, OS, CUDA, and cuDNN compatibility; do not assume that installing the package automatically enables GPU execution.

## Run

```bash
python train.py
python search.py
python search.py --query-idx 25 --k 10
python eval.py
```

The first training run downloads CIFAR-10 through Keras. Run training before search or evaluation. Evaluation uses chunked matrix multiplication and top-k partitioning instead of allocating the full 10,000 x 50,000 similarity matrix.

## Model and preprocessing

- Input: 32 x 32 RGB images.
- Normalization: channel-wise CIFAR-10 mean [0.4914, 0.4822, 0.4465] and standard deviation [0.2470, 0.2435, 0.2616].
- CNN: two Conv2D-BatchNorm-ReLU layers per block, with 32, 64, and 128 filters, followed by max pooling.
- Embedding: 128 dimensions, batch-normalized and extracted before classification dropout.
- Classifier: 10 logits trained with sparse categorical cross-entropy from logits.
- Optimizer: Adam (1e-3), with early stopping and reduce-on-plateau callbacks.

The retrieval representation is the output of the emb_bn layer: the Dense embedding projection followed by batch normalization. Classification dropout is not part of the retrieval representation.

## Metrics

Relevance is defined by matching CIFAR-10 class labels. Precision@10 is the fraction of the ten retrieved images sharing the query label, averaged over all test queries. mAP@10 follows the implementation specification: for each query, average precision values at relevant ranks among the first ten results, then average across queries.

These are class-based proxy metrics; same-class images are not necessarily semantically or visually interchangeable. Results are not hard-coded: run python eval.py and record measured values for the exact trained checkpoint.

## Artifacts

Generated files are written to artifacts/ and excluded from version control:

- best_model.keras, embedder.keras
- train_embeddings.npy, test_embeddings.npy
- train_labels.npy, test_labels.npy
- Search and evaluation PNG visualizations

## Tests

```bash
python -m pip install pytest
python -m pytest
```

## License

GNU General Public License v3.0. See LICENSE.
