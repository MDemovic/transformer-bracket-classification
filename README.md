# Transformer Bracket Classification

An academic Machine Learning 2 project investigating whether compact Transformers can recognize correctly nested brackets and generalize to longer sequences.

## Overview

The classifier distinguishes valid sequences such as `([{}])` from invalid sequences such as `([)]`. The project began with parentheses only, then expanded to three bracket types. The included implementation is the final multi-bracket version.

The experiments investigate model size, attention patterns, positional information and length extrapolation. A conventional stack-based validator is used to generate and check synthetic labels, not as the neural network's prediction mechanism.

## Architecture

- PyTorch Transformer classifier with token embeddings and a CLS classification token.
- Custom encoder layers using multi-head self-attention, residual connections, layer normalization and feed-forward networks.
- Padding masks and ALiBi-style distance-dependent attention biases.
- Final configuration: embedding dimension 32, 2 attention heads, 3 layers, 38,434 trainable parameters.
- Training uses Adam, cross-entropy loss and dynamically generated examples with 1–20 bracket pairs.

## Results

The supplied checkpoint was evaluated on the 1,000 included examples (500 easy and 500 hard). These results reproduce the final configuration reported in `report.pdf`.

| Sequence length (brackets) | Examples | Accuracy | ROC-AUC |
| --- | ---: | ---: | ---: |
| All | 1,000 | 80.50% | 0.9435 |
| Short (up to 40) | 623 | 99.20% | 0.9994 |
| Medium (41–100) | 26 | 100.00% | N/A (single class) |
| Long (over 100) | 351 | 45.87% | 0.6568 |

### Model-size experiments

Historical results from the project report for the ALiBi-style model variants:

| Embedding | Heads | Layers | Parameters | Accuracy | ROC-AUC | Short accuracy | Long accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 2 | 2 | 25,730 | 78.60% | 0.9286 | 94.06% | 49.57% |
| 32 | 2 | 3 | 38,434 | 80.50% | 0.9435 | 99.20% | 45.87% |
| 32 | 2 | 4 | 51,138 | 80.20% | 0.9192 | 99.68% | 44.16% |
| 32 | 4 | 2 | 25,730 | 79.90% | 0.8669 | 99.20% | 44.16% |
| 64 | 4 | 4 | 200,578 | 80.20% | 0.9121 | 99.84% | 43.87% |

Increasing model capacity improved short-sequence accuracy in these experiments, but did not solve length extrapolation. The model is not a reliable general-purpose bracket validator. Attention visualizations offer exploratory insights, not proof of the algorithm learned by the model.

## Repository contents

| File | Purpose |
| --- | --- |
| `model.py` | Transformer architecture |
| `train.py` | Model training |
| `generatorV2.py` | Synthetic sequences, validation and token encoding |
| `createTests.py` | Evaluation dataset generation |
| `evaluate.py` | Accuracy and ROC-AUC, including length-based breakdown |
| `attention.py` | Attention head visualization |
| `easy.json`, `hard.json` | Supplied evaluation datasets |
| `model.pt` | Trained checkpoint for the final three-layer model |
| `report.pdf` | Original project report, including earlier experiments |

## Running locally

Install dependencies in a Python environment:

```bash
python -m pip install -r requirements.txt
```

Evaluate the included checkpoint without retraining:

```bash
python evaluate.py
```

Visualize attention:

```bash
python attention.py
```

Optional: train a new model (this overwrites `model.pt`):

```bash
python train.py
```

Optional: regenerate the evaluation datasets (this overwrites the included JSON files):

```bash
python createTests.py
```

Training and evaluation support CUDA when available, otherwise CPU. Run commands from the repository root. Results from retraining may differ from the supplied checkpoint.

## Author and context

Martin Demovič — academic Machine Learning 2 project. See `report.pdf` for the experimental process, debugging and limitations.
