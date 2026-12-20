# 📋 خلاصه اجرایی پروژه: Image Retrieval روی CIFAR-10

> **هدف این سند**: مشخصات کامل و خودکفا برای یک ایجنت خودکار (یا توسعه‌دهنده) تا کد را پیاده‌سازی، تست و روی GitHub منتشر کند. تمام تصمیم‌های فنی، ساختار فایل‌ها، پارامترها، معیارها و مسیر توسعه آینده در اینجا آمده است.

---

## ۱. خلاصه پروژه (Executive Summary)

| مورد | مقدار |
|---|---|
| **نام پروژه** | `cifar10-image-retrieval` |
| **نوع** | Content-Based Image Retrieval (CBIR) |
| **دیتاست** | CIFAR-10 (۵۰k train, ۱۰k test, ۳۲×۳۲×۳, ۱۰ کلاس) |
| **فریمورک** | TensorFlow 2.x (Keras API) |
| **سخت‌افزار هدف** | NVIDIA GTX 1650 (4GB VRAM) |
| **رویکرد** | آموزش CNN از صفر (classification) → استخراج embedding از لایه penultimate → جستجوی cosine |
| **خروجی نهایی** | برای یک query تصادفی از test، top-10 مشابه از train + ارزیابی P@10 و mAP@10 روی کل test |
| **زبان** | Python 3.10+ |

---

## ۲. معماری مدل (Model Architecture)

### ۲.۱ ساختار CNN

ورودی: `(32, 32, 3)` — نرمال‌شده با mean/std استاندارد CIFAR-10

```
Input (32,32,3)
│
├─ Block 1: Conv(32,3,same,no-bias) → BN → ReLU
│           Conv(32,3,same,no-bias) → BN → ReLU
│           MaxPool(2)                         → (16,16,32)
│
├─ Block 2: Conv(64,3,same,no-bias) → BN → ReLU
│           Conv(64,3,same,no-bias) → BN → ReLU
│           MaxPool(2)                         → (8,8,64)
│
├─ Block 3: Conv(128,3,same,no-bias) → BN → ReLU
│           Conv(128,3,same,no-bias) → BN → ReLU
│           MaxPool(2)                         → (4,4,128)
│
├─ GlobalAveragePooling2D                      → (128,)
│
├─ Dense(128, name="embedding")                → embedding (128-d)
├─ BatchNormalization(name="emb_bn")           → embedding نهایی
│
├─ Dropout(0.3)
└─ Dense(10, name="logits")                    → logits (بدون softmax)
```

### ۲.۲ مدل دو-خروجی

مدل اصلی `cifar_cnn` دو خروجی دارد:
- `logits`: shape `(batch, 10)` — برای loss classification
- `embedding`: shape `(batch, 128)` — برای retrieval

**نکته پیاده‌سازی مهم**: چون `embedding` loss ندارد، در `model.fit` باید با trick زیر هندل شود:

```python
def add_dummy_emb(ds):
    return ds.map(lambda x, y: (x, {"logits": y, "embedding": y}))
```

و در `compile` فقط loss برای `logits` تعریف شود:

```python
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss={"logits": tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)},
    metrics={"logits": ["accuracy"]},
)
```

### ۲.۳ مدل Embedder (برای inference)

بعد از training، یک مدل جدا ساخته می‌شود که فقط embedding را برمی‌گرداند:

```python
embed_model = models.Model(
    inputs=model.input,
    outputs=model.get_layer("embedding").output,
    name="embedder",
)
embed_model.save("artifacts/embedder.keras")
```

### ۲.۴ تعداد پارامترها و حافظه
- پارامترها: ~۲–۳ میلیون
- Batch size: 128 (در 4GB VRAM راحت جا می‌شود)
- زمان تخمینی training: ۱۵–۳۰ دقیقه برای ۴۰ epoch روی GTX 1650

---

## ۳. پایپ‌لاین داده (Data Pipeline)

### ۳.۱ بارگذاری و نرمال‌سازی

```python
MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD  = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)

def normalize(x):
    x = x.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return x
```

**قانون طلایی**: همین تابع normalization باید **دقیقاً یکسان** برای train، test و query استفاده شود.

### ۳.۲ Data Augmentation (فقط train)

```python
augment = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomTranslation(height_factor=0.1, width_factor=0.1),
])
```

- **فقط روی train** اعمال می‌شود
- val/test و query **بدون augmentation**
- برای استخراج embedding نهایی، از train **بدون augmentation** استفاده می‌شود

### ۳.۳ ساخت Dataset

```python
train_ds = (
    tf.data.Dataset.from_tensor_slices((x_train_n, y_train))
    .shuffle(10000, seed=SEED)
    .batch(BATCH_SIZE)
    .map(lambda x, y: (augment(x, training=True), y),
         num_parallel_calls=tf.data.AUTOTUNE)
    .prefetch(tf.data.AUTOTUNE)
)

val_ds = (  # val = test set، بدون augmentation
    tf.data.Dataset.from_tensor_slices((x_test_n, y_test))
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)
```

### ۳.۴ استخراج Embedding (بدون augmentation)

```python
train_plain = (
    tf.data.Dataset.from_tensor_slices((x_train_n, y_train))
    .batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
)
# ... استخراج batch به batch، سپس L2 normalize و ذخیره
```

---

## ۴. هایپرپارامترها و تنظیمات

| پارامتر | مقدار | توضیح |
|---|---|---|
| `SEED` | 42 | Reproducibility |
| `EMBED_DIM` | 128 | ابعاد embedding |
| `BATCH_SIZE` | 128 | |
| `EPOCHS` | 40 | با EarlyStopping |
| `optimizer` | Adam | lr = 1e-3 |
| `loss` | SparseCategoricalCrossentropy(from_logits=True) | |
| `EarlyStopping` | monitor=val_logits_accuracy, patience=8, restore_best_weights=True | |
| `ReduceLROnPlateau` | monitor=val_logits_accuracy, factor=0.5, patience=4, min_lr=1e-6 | |
| `ModelCheckpoint` | monitor=val_logits_accuracy, save_best_only=True | |
| `Dropout` | 0.3 | فقط روی مسیر classification |
| `BN` | بعد از هر Conv | |
| `use_bias` | False در Convها (چون BN جبران می‌کند) | |

---

## ۵. ساختار فایل‌ها و پوشه‌ها

```
cifar10-image-retrieval/
│
├── README.md                  # مستندات پروژه (نصب، اجرا، نتایج)
├── requirements.txt           # وابستگی‌ها
├── .gitignore                 # artifacts/, __pycache__/, *.pyc
├── LICENSE                    # مثلاً MIT
│
├── train.py                   # آموزش + استخراج + ذخیره embedding
├── search.py                  # جستجو برای یک query تصادفی
├── eval.py                    # ارزیابی کامل روی test + نمایش چشمی
│
├── artifacts/                 # (در gitignore) خروجی‌های آموزش
│   ├── best_model.keras
│   ├── embedder.keras
│   ├── train_embeddings.npy   # (50000, 128) float32 L2-normalized
│   ├── test_embeddings.npy    # (10000, 128) float32 L2-normalized
│   ├── train_labels.npy       # (50000,) int32
│   ├── test_labels.npy        # (10000,) int32
│   ├── search_query_*.png
│   └── eval_query_*.png
│
└── tests/                     # (اختیاری) تست‌های واحد
    └── test_shapes.py
```

---

## ۶. مشخصات هر فایل (Implementation Spec)

### ۶.۱ `train.py`

**مسئولیت‌ها**:
1. تعیین seed (`tf`, `np`)
2. بارگذاری CIFAR-10
3. نرمال‌سازی + ساخت `train_ds` (با augmentation) و `val_ds` (بدون)
4. ساخت مدل با `build_model()`
5. `compile` با loss فقط روی `logits`
6. `fit` با `add_dummy_emb` trick + callbackها
7. ساخت `embed_model` (فقط خروجی embedding)
8. استخراج embedding برای train و test (بدون augmentation)
9. L2 normalization: `emb / (norm(emb) + 1e-12)`
10. ذخیره در `artifacts/`:
    - `train_embeddings.npy`, `test_embeddings.npy`
    - `train_labels.npy`, `test_labels.npy`
    - `embedder.keras`
    - `best_model.keras` (از checkpoint)

**توابع کلیدی**:
- `load_cifar10() → ((x_train, y_train), (x_test, y_test))`
- `normalize(x) → np.ndarray float32`
- `make_datasets(...) → (train_ds, val_ds, x_train_n, x_test_n)`
- `build_model(embed_dim=128) → tf.keras.Model` (دو خروجی)
- `train()` — main function
- `extract(ds, n) → np.ndarray` (L2-normalized)

**خروجی کنسولی انتظاری**:
```
✔ Saved embeddings to artifacts/
  train: (50000, 128), test: (10000, 128)
```

---

### ۶.۲ `search.py`

**مسئولیت‌ها**:
1. بارگذاری `train_embeddings.npy`, `test_embeddings.npy`, `embedder.keras`
2. انتخاب یک `query_idx` تصادفی از test (یا ورودی اختیاری)
3. نرمال‌سازی query با **همان** `normalize()`
4. استخراج embedding query با `embedder` (training=False)
5. L2 normalize مجدد query embedding
6. محاسبه `sims = train_emb @ q_emb` (cosine)
7. `top_k = np.argsort(-sims)[:10]`
8. نمایش grid: ردیف بالا query، ردیف پایین top-10 با label و score
9. ذخیره PNG در `artifacts/search_query_{idx}.png`
10. چاپ متنی: `P@10 = hits/10`

**تابع `search(query_idx=None, k=10)`**:
- اگر `query_idx=None` → تصادفی
- برگرداند: `(query_idx, top_k_indices, top_k_scores)`

**نکته مهم**: متغیر `sigs = sims[top_k]` قبل از حلقه نمایش تعریف شود.

---

### ۶.۳ `eval.py`

**مسئولیت‌ها**:
1. بارگذاری embeddingها و labelها
2. ارزیابی روی **کل test set** (۱۰k query)
3. محاسبه:
   - **P@10**: میانگین `(تعداد هم‌کلاس در top-10) / 10`
   - **mAP@10**: میانگین `AP@10` روی همه queryها
4. نمایش چشمی ۳ query تصادفی (ذخیره PNG)
5. چاپ نتایج نهایی

**تابع `average_precision_at_k(rel, k)`**:
```python
def average_precision_at_k(rel, k):
    """
    rel: bool array به طول k
    AP@k = mean(precision at each relevant rank)
    """
    if rel.sum() == 0:
        return 0.0
    precisions = []
    hits = 0
    for i, r in enumerate(rel):
        if r:
            hits += 1
            precisions.append(hits / (i + 1))
    return float(np.mean(precisions))
```

**بهینه‌سازی حافظه (مهم)**:
- ماتریس `test_emb @ train_emb.T` = ۱۰۰۰۰×۵۰۰۰۰×4B ≈ ۲GB → **chunked**
- `CHUNK = 1000`
- استفاده از `np.argpartition(-sims, K, axis=1)[:, :K]` به‌جای `argsort` کامل
- مرتب‌سازی داخل K با `argsort` روی scores

```python
CHUNK = 1000
for start in range(0, len(test_emb), CHUNK):
    end = min(start + CHUNK, len(test_emb))
    sims = test_emb[start:end] @ train_emb.T      # (chunk, 50000)
    top_idx = np.argpartition(-sims, K, axis=1)[:, :K]
    rows = np.arange(top_idx.shape[0])[:, None]
    top_scores = sims[rows, top_idx]
    order = np.argsort(-top_scores, axis=1)
    top_idx = top_idx[rows, order]
    # ... محاسبه P@K و AP@K
```

**خروجی کنسولی انتظاری**:
```
=== Evaluation on 10000 test queries ===
Precision@10: 0.7xxx
mAP@10      : 0.6xxx
Saved eval_query_XXXX.png (×3)
```

---

## ۷. معیارهای موفقیت و ارزیابی

### ۷.۱ معیار اصلی: **P@10 (class-based)**
- برای هر query از test، از ۱۰ نتیجه از train، چند تا **همان کلاس query** هستند؟
- میانگین روی کل test set

### ۷.۲ معیار جامع: **mAP@10**
- برای هر query، `AP@10` محاسبه و میانگین گرفته می‌شود
- حساس‌تر به **ترتیب** نتایج (برخلاف P@K)

### ۷.۳ مقدار انتظاری (با این معماری)

| معیار | محدوده انتظاری |
|---|---|
| Classification accuracy (test) | ۸۵–۹۰٪ |
| **P@10** | ۰٫۷۵–۰٫۸۵ |
| **mAP@10** | ۰٫۷۰–۰٫۸۰ |

### ۷.۴ محدودیت معیار class-based
تصاویر هم‌کلاس همیشه بصریاً مشابه نیستند (مثلاً دو «هواپیما» با زاویه متفاوت). این معیار **تقریبی** است اما استاندارد و قابل محاسبه خودکار.

---

## ۸. وابستگی‌ها (`requirements.txt`)

```
tensorflow>=2.15.0
numpy>=1.24.0
matplotlib>=3.7.0
```

**نکته برای GTX 1650**: نیاز به CUDA 11.8+ و cuDNN 8.6+ (سازگار با TF 2.15). اگر نصب CUDA دردسر داشت، `tensorflow[and-cuda]` یا نصب از طریق conda توصیه می‌شود.

---

## ۹. دستورالعمل اجرا (Runbook)

```bash
# 1. Clone و setup
git clone https://github.com/<user>/cifar10-image-retrieval.git
cd cifar10-image-retrieval
python -m venv venv
source venv/bin/activate          # Linux/Mac
# venv\Scripts\activate           # Windows
pip install -r requirements.txt

# 2. بررسی GPU
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

# 3. آموزش (۱۵–۳۰ دقیقه روی 1650)
python train.py

# 4. تست یک query تصادفی
python search.py

# 5. ارزیابی کامل
python eval.py
```

---

## ۱۰. `.gitignore` پیشنهادی

```
artifacts/
__pycache__/
*.pyc
*.pyo
.ipynb_checkpoints/
venv/
.env
*.keras
*.npy
.DS_Store
```

**نکته**: `artifacts/` را در gitignore بگذارید تا فایل‌های حجیم (embeddingها، مدل) به GitHub push نشوند. در README توضیح دهید که کاربر باید `train.py` را اجرا کند.

---

## ۱۱. README.md — ساختار پیشنهادی

```markdown
# CIFAR-10 Image Retrieval

Content-Based Image Retrieval روی CIFAR-10 با CNN آموزش‌دیده از صفر.

## نتایج
- P@10: 0.XX
- mAP@10: 0.XX
- (تصویر نمونه search)

## نصب
...

## اجرا
...

## معماری
...

## مسیر توسعه آینده
...
```

---

## ۱۲. مسیر توسعه و بهینه‌سازی‌های آینده (Future Work)

### ۱۲.۱ بهبودهای کوتاه‌مدت (آسان، تأثیر متوسط)

| # | بهبود | توضیح | تأثیر انتظاری |
|---|---|---|---|
| ۱ | **Backbone قوی‌تر** | ResNet18-small (با input 32×32 تطبیق‌داده‌شده) | +۵–۸٪ mAP |
| ۲ | **Mixup / CutMix** | Augmentation قوی‌تر در training | +۳–۵٪ accuracy |
| ۳ | **Cosine Annealing LR** | به‌جای ReduceLROnPlateau | همگرایی بهتر |
| ۴ | **Label Smoothing** | `SparseCategoricalCrossentropy(label_smoothing=0.1)` | +۱–۲٪ |
| ۵ | **Test-Time Augmentation** | برای query: میانگین embedding چند flip | +۲–۳٪ mAP |

### ۱۲.۲ بهبودهای میان‌مدت (متوسط، تأثیر بالا)

| # | بهبود | توضیح |
|---|---|---|
| ۶ | **Triplet Loss** | آموزش مستقیم برای فضای embedding با `batch-hard mining`. نیاز به `tfa` یا پیاده‌سازی دستی. معمولاً +۵–۱۰٪ mAP |
| ۷ | **ArcFace / CosFace** | head تفکیک‌پذیرتر با margin. +۵–۸٪ |
| ۸ | **Contrastive Learning (SimCLR-style)** | self-supervised، بدون نیاز به label برای pretraining |
| ۹ | **Embedding dim tuning** | تست 64/128/256/512 |
| ۱۰ | **Multi-crop TTA** | query را با چند crop/flip استخراج و میانگین |

### ۱۲.۳ بهبودهای بلندمدت (پیچیده، تأثیر بالا)

| # | بهبود | توضیح |
|---|---|---|
| ۱۱ | **FAISS / ScaNN** | اگر gallery بزرگ‌تر شد (مقیاس میلیونی) → ANN search |
| ۱۲ | **Re-ranking** | با featureهای محلی (R-MAC, GeM) یا مدل دوم |
| ۱۳ | **Knowledge Distillation** | از مدل بزرگ‌تر به سبک‌تر |
| ۱۴ | **Quantization / TFLite** | برای deployment روی edge |
| ۱۵ | **Hard negative mining** | در triplet loss برای کیفیت بالاتر |

### ۱۲.۴ بهبودهای ارزیابی

- **Recall@K** (K=1,5,10,20)
- **NDCG@K**
- **Query expansion** (میانگین embedding query با top-k اولیه → جستجوی دوم)
- **ارزیابی روی query خارج از دیتاست** (out-of-domain)

---

## ۱۳. نکات مهم پیاده‌سازی (Gotchas)

1. **همان normalization** برای train/test/query — هرگونه اختلاف باعث افت شدید می‌شود.
2. **embedding قبل از dropout** — dropout فقط روی مسیر classification.
3. **L2 normalize قبل از ذخیره** — تا در search فقط `@` کافی باشد.
4. **بدون augmentation در استخراج embedding** — query باید clean باشد.
5. **chunking در eval** — جلوگیری از OOM.
6. **`argpartition` به‌جای `argsort`** — سرعت.
7. **`restore_best_weights=True`** در EarlyStopping — مدل نهایی بهترین val accuracy را دارد.
8. **ذخیره `embedder.keras` جدا** — تا در search/eval نیازی به بازسازی گراف نباشد.
9. **Reproducibility**: `tf.random.set_seed`, `np.random.seed`, `shuffle(seed=SEED)`.
10. **GTX 1650**: اگر OOM داد، `BATCH_SIZE` را به 64 کاهش دهید.

---

## ۱۴. چک‌لیست تحویل به ایجنت خودکار

- [ ] ساختار پوشه‌ها طبق بخش ۵
- [ ] `requirements.txt` طبق بخش ۸
- [ ] `.gitignore` طبق بخش ۱۰
- [ ] `train.py` با تمام توابع بخش ۶.۱
- [ ] `search.py` با تمام توابع بخش ۶.۲ (شامل `sigs = sims[top_k]`)
- [ ] `eval.py` با chunking و `argpartition` طبق بخش ۶.۳
- [ ] `README.md` با ساختار بخش ۱۱
- [ ] `LICENSE` (MIT)
- [ ] اجرای موفق `train.py` → تولید `artifacts/`
- [ ] اجرای موفق `search.py` → تولید PNG
- [ ] اجرای موفق `eval.py` → چاپ P@10 و mAP@10
- [ ] ثبت اعداد نهایی در README
- [ ] Push به GitHub (بدون `artifacts/`)

---

## ۱۵. جمع‌بندی یک‌خطی

> **CNN سبک ۳-block روی CIFAR-10 از صفر train می‌شود → embedding 128-d از لایه penultimate استخراج و L2-normalize و ذخیره می‌شود → query تصادفی از test با cosine در train جستجو می‌شود → top-10 برگردانده و با P@10 و mAP@10 روی کل test ارزیابی می‌شود.**

---

**پایان سند.** این مشخصات برای پیاده‌سازی خودکار کافی است. هرگونه ابهام در جزئیات را می‌توان با مراجعه به بخش‌های ۶ (Implementation Spec) و ۱۳ (Gotchas) رفع کرد.