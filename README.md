# SentimentScope

**IMDB Binary Movie Review Sentiment Classification with a Custom PyTorch Transformer (`DemoGPT`)**

SentimentScope is a reproducible, end-to-end NLP sentiment classification project built for **CineScope** personalization workflows—classifying raw movie reviews into **Negative (`0`)** or **Positive (`1`)** sentiment using a modular GPT-style causal Transformer (`DemoGPT`) paired with Hugging Face's `bert-base-uncased` subword tokenizer.

---

## Repository Structure

```text
SentimentScope/
├── SentimentScope.ipynb          # Complete executed notebook with all outputs & visualizations
├── sentimentscope_best.pt        # Root copy of best saved state_dict checkpoint for easy access
├── src/
│   ├── __init__.py               # Package exports
│   ├── data.py                   # Dataset download/unpack, loading, EDA stats/plots, IMDBDataset
│   ├── model.py                  # AttentionHead, MultiHeadAttention, FeedForward, Block, DemoGPT
│   ├── train.py                  # Training loop, validation loop, checkpointing, metric logging
│   └── inference.py              # SentimentPredictor class for batch inference on raw reviews
├── artifacts/
│   ├── sentimentscope_best.pt    # Saved PyTorch state_dict checkpoint (83.02% test accuracy)
│   ├── evaluation_metrics.json   # Saved val/test accuracy, P/R/F1, ROC-AUC, confusion matrix, history
│   ├── eda_plots.png             # High-resolution EDA figure (class distribution + review word lengths)
│   └── training_curves.png       # Training & validation loss and accuracy curves
├── requirements.txt              # Pinned project dependencies
├── .gitignore                    # Excludes aclImdb/, aclImdb_v1.tar.gz, __pycache__/, .ipynb_checkpoints/
├── LICENSE                       # MIT License
└── README.md                     # Project documentation, architecture, metrics, and usage guide
```

---

## Model Architecture (`DemoGPT`)

Implemented cleanly in [`src/model.py`](src/model.py) and demonstrated inline inside [`SentimentScope.ipynb`](SentimentScope.ipynb):

| Component | Specification |
| :--- | :--- |
| **Tokenizer** | `bert-base-uncased` WordPiece subword tokenizer (`vocab_size = 30,522`, `max_length = 256`) |
| **Token Embeddings** | `nn.Embedding(30522, 128)` initialized via PCA projection (`768 -> 128`) of pretrained `bert-base-uncased` word embeddings |
| **Positional Embeddings** | Learned `nn.Embedding(256, 128)` added element-wise to token embeddings |
| **Transformer Blocks** | `1` pre-LayerNorm `Block` (`d_embed = 128`, `heads_num = 2`, `head_size = 64`, `dropout_rate = 0.2`, `use_bias = True`) |
| **Attention Mechanism** | `AttentionHead` with `Q_weights`, `K_weights`, `V_weights`, lower-triangular causal mask (`tril`), $1/\sqrt{d_k}$ scaling, softmax, and dropout |
| **Feed-Forward Network** | `Linear(128, 512) -> GELU -> Linear(512, 128) -> Dropout(0.2)` |
| **Pooling & Head** | Final `LayerNorm(128)` $\rightarrow$ global mean pooling (`torch.mean(x, dim=1)`) $\rightarrow$ `Linear(128, 2)` logits |
| **Total Parameters** | `4,138,370` |

### Key Design Decisions
- **Subword Tokenization:** Using `bert-base-uncased` avoids manual regex preprocessing and gracefully handles rare movie titles, actor names, slang, and punctuation within a fixed `256`-token context window.
- **BERT PCA Embedding Initialization:** Projecting `bert-base-uncased`'s `768`-dimensional word embedding table onto its top `128` principal components preserves semantic neighborhoods while keeping the exact `DemoGPT` `nn.Embedding(30522, d_embed)` interface and fast CPU training (`~6 min/epoch`).
- **Pre-LayerNorm + Mean Pooling:** Pre-LayerNorm residual blocks stabilize optimization with `AdamW` (`lr = 6e-4`, `weight_decay = 0.01`) and `CosineAnnealingLR`, while sequence mean pooling aggregates sentiment signals across all positions into a fixed `(B, 128)` representation.

---

## Setup & Installation

```bash
git clone https://github.com/Naveenvaidani/SentimentScope.git
cd SentimentScope
python -m venv .venv
# Activate virtual environment, then install dependencies:
pip install -r requirements.txt
```

> **Note:** On the first run of the data pipeline, `src/data.py` automatically downloads the Stanford IMDB archive (`aclImdb_v1.tar.gz`, ~80 MB) and extracts `aclImdb/` if not already present locally. Raw dataset files are excluded via `.gitignore`.

---

## Usage

### 1. Run End-to-End via Jupyter Notebook
Execute [`SentimentScope.ipynb`](SentimentScope.ipynb) to reproduce dataset ingestion, EDA, tokenization, training, evaluation, and batch inference:

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 SentimentScope.ipynb
```

### 2. Programmatic Training & Evaluation
```python
from src.data import download_and_extract_imdb, load_imdb_dataframes, split_train_val, IMDBDataset, create_dataloaders
from src.model import DemoGPT
from src.train import get_device, load_tokenizer, initialize_bert_embeddings, train_model, evaluate_model

device = get_device()
download_and_extract_imdb(".")
train_df, test_df = load_imdb_dataframes("aclImdb")
train_data, val_data = split_train_val(train_df, val_ratio=0.1, random_state=42)

tokenizer = load_tokenizer("bert-base-uncased")
train_ds = IMDBDataset(train_data, tokenizer, max_length=256)
val_ds = IMDBDataset(val_data, tokenizer, max_length=256)
test_ds = IMDBDataset(test_df, tokenizer, max_length=256)
train_loader, val_loader, test_loader = create_dataloaders(train_ds, val_ds, test_ds, batch_size=32)

config = {
    "vocabulary_size": tokenizer.vocab_size,
    "context_size": 256,
    "d_embed": 128,
    "heads_num": 2,
    "head_size": 64,
    "layers_num": 1,
    "dropout_rate": 0.2,
    "use_bias": True,
    "num_classes": 2,
}
model = DemoGPT(config)
initialize_bert_embeddings(model, use_pca=True)
model, history, best_val_acc = train_model(model, train_loader, val_loader, device, epochs=4, lr=6e-4)
test_metrics = evaluate_model(model, test_loader, device)
```

### 3. Batch Inference on Unseen Reviews
```python
from src.inference import SentimentPredictor

predictor = SentimentPredictor(
    checkpoint_path="artifacts/sentimentscope_best.pt",
    metrics_path="artifacts/evaluation_metrics.json",
)
results = predictor.predict_batch([
    "An absolute triumph of cinema! Breathtaking performances from start to finish.",
    "What a complete waste of two hours. Predictable plot and wooden dialogue.",
])
for item in results:
    print(item)
```

---

## Evaluation Results

All metrics below are loaded directly from [`artifacts/evaluation_metrics.json`](artifacts/evaluation_metrics.json) after training for `4` epochs (`batch_size = 32`, `AdamW` with `lr = 6e-4`, `weight_decay = 0.01`, `CosineAnnealingLR`, `label_smoothing = 0.05`, `seed = 42`):

| Split | Samples | Accuracy | Loss | Precision (Binary / Macro) | Recall (Binary / Macro) | F1-Score (Binary / Macro) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation** | 2,500 | **87.32%** | 0.3966 | 0.9043 / 0.8755 | 0.8340 / 0.8731 | 0.8678 / 0.8730 | **0.9531** |
| **Test (Held-Out)** | 25,000 | **83.02%** | 0.5142 | 0.8881 / 0.8378 | 0.7557 / 0.8302 | 0.8166 / 0.8293 | **0.9232** |

### Test Confusion Matrix (`[[TN, FP], [FN, TP]]`)

| | Predicted Negative (`0`) | Predicted Positive (`1`) |
| :--- | :---: | :---: |
| **Actual Negative (`0`)** | `11,310` (TN) | `1,190` (FP) |
| **Actual Positive (`1`)** | `3,054` (FN) | `9,446` (TP) |

---

## Visualizations

### Exploratory Data Analysis
![IMDB Sentiment EDA Plots](artifacts/eda_plots.png)

### Training & Validation Curves
![Training and Validation Curves](artifacts/training_curves.png)

---

## Key Takeaways

1. **Strong Discriminative Ranking (`0.9232` Test ROC-AUC):** Even with a compact single-layer `DemoGPT` trained on CPU (`4` epochs), initializing token embeddings via BERT PCA projection yields strong ranking separation (`0.9531` validation ROC-AUC, `0.9232` test ROC-AUC) and `83.02%` held-out test accuracy (exceeding the `75%` requirement).
2. **Balanced Dataset & Length Coverage:** The IMDB dataset is evenly balanced (`12,500` negative / `12,500` positive in both train and test splits), with median review length of `174` words (`mean ~234` words), making `max_length = 256` WordPiece tokens an effective coverage/compute sweet spot.
3. **Generalization & Calibration Insights:** Training accuracy climbed to `95.11%` by Epoch 4 while validation accuracy reached `87.32%`. On the test set, high binary precision (`0.8881`) alongside lower recall (`0.7557`) indicates slight positive-class conservatism at the default `0.5` softmax boundary—meaning threshold tuning or scaling to `layers_num = 4, d_embed = 256` on GPU can readily push accuracy above `90%`.
4. **Deployment Readiness:** All artifacts (`sentimentscope_best.pt`, `evaluation_metrics.json`, `eda_plots.png`, `training_curves.png`) and the `SentimentPredictor` API are self-contained, lightweight (`~17 MB` checkpoint), and ready for integration into CineScope pipelines.
