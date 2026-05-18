# BERT From Scratch

A minimal, educational BERT-style encoder implemented from scratch in pure Python with no external tensor library. It includes core pieces such as token/position/segment embeddings, multi-head self-attention, feed-forward blocks, and layer normalization. The implementation is designed to be simple and easy to understand, making it ideal for learning how BERT works under the hood. It also includes a comprehensive suite of unit tests using pytest to verify the correctness of each component.

## Project layout

```text
BERT-From-Scratch/
├── mybert/                     # Library code (pure Python, list-based tensors)
│   ├── __init__.py             # Base interfaces: Module, Layer, Model
│   ├── bert.py                 # MultiheadAttention, BertBlock, Bert
│   ├── layers.py               # Embedding, SeqLinear, LayerNorm, attention, etc.
│   ├── mat_func.py             # Matrix utilities
│   └── vec_func.py             # Vector utilities
├── test/                       # Pytest unit tests
│   ├── attention_u.py
│   ├── bert_u.py
│   ├── embedding_u.py
│   ├── lin_u.py
│   ├── mat_func_u.py
│   ├── norm_u.py
│   └── vec_func_u.py
├── README.md
├── LICENSE
├── .gitignore
└── .pytest_cache/              # Pytest cache (auto-generated)
```

## Requirements

- Python 3.9+ (recommended)
- `pytest`

Install pytest:

```bash
python -m pip install -U pytest
```

## Run tests

From the repository root:

```bash
pytest -q test
```

Note: the test files are named `*_u.py`, so they may not be auto-discovered by pytest unless you point it at `test/`.

## Quick usage

The public API is a small set of classes under `mybert`.

```python
from mybert.bert import Bert

# Hyperparameters
vocab_size = 10
max_len = 5
dim_model = 6
num_heads = 2
dim_ff = 4
num_layers = 2

model = Bert(
    vocab_size=vocab_size,
    max_len=max_len,
    dim_model=dim_model,
    num_heads=num_heads,
    dim_ff=dim_ff,
    num_layers=num_layers,
)

# Inputs are Python lists (batch-first)
# token_ids:    [batch, seq_len] ints
# segment_ids:  [batch, seq_len] ints
# mask:         [batch, seq_len] booleans (True = keep/visible)

token_ids = [
    [1, 1, 2, 3, 0],
    [5, 7, 2, 0, 0],
]
segment_ids = [
    [0, 0, 0, 0, 1],
    [0, 0, 0, 1, 1],
]
mask = [
    [True, True, True, True, True],
    [True, True, True, True, False],
]

Y = model.forward(token_ids, segment_ids, mask=mask)
print(len(Y), len(Y[0]), len(Y[0][0]))  # batch, seq_len, dim_model
```

## License

This project is licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.