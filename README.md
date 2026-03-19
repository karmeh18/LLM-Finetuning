# LLM Fine-tuning for Domain Adaptation — Hugging Face & BERT

Fine-tune a pre-trained **BERT** model on a custom text classification dataset
using the Hugging Face Transformers library. Understand every step from
tokenisation to evaluation.

---

## What This Project Does

Pre-trained LLMs like BERT are trained on massive general corpora (Wikipedia,
BookCorpus). They understand language well but may perform poorly on narrow
domain tasks like:

- Classifying customer support tickets by category
- Detecting sentiment in financial news
- Labelling medical notes by urgency

**Fine-tuning** adapts BERT's weights to your specific task using a small
labelled dataset. The result is a model that combines BERT's language
understanding with your domain knowledge.

```
Pre-trained BERT
(general language)
        │
        ▼
  Fine-tuning Loop
  (your labelled data)
        │
     ┌──┴──┐
     │     │
   Train  Validate
   Loss   F1 Score
     │     │
     └──┬──┘
        │
        ▼
 Domain-Adapted BERT
 (your classification task)
        │
        ▼
  Inference on new text
```

---

## Project Structure

```
project2_llm_finetuning/
│
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
│
├── data/
│   ├── train.csv              # Training data (text, label)
│   ├── val.csv                # Validation data
│   ├── test.csv               # Test data (held-out, never seen during training)
│   └── generate_sample_data.py   # Script to generate sample dataset
│
├── src/
│   ├── __init__.py
│   ├── dataset.py             # Custom PyTorch Dataset + tokenisation
│   ├── model.py               # BERT model wrapper with classification head
│   ├── trainer.py             # Training loop, evaluation, early stopping
│   ├── metrics.py             # Accuracy, F1, confusion matrix
│   └── utils.py               # Helpers, seed setting, device detection
│
├── train.py                   # Main training script (CLI)
├── predict.py                 # Run inference on new text
├── evaluate.py                # Full evaluation on test set + confusion matrix
└── notebooks/
    └── walkthrough.ipynb      # Step-by-step Jupyter explanation
```

---

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/bert-finetuning.git
cd bert-finetuning
pip install -r requirements.txt

# Generate sample data
python data/generate_sample_data.py

# Train the model
python train.py --epochs 3 --batch_size 16

# Evaluate on test set
python evaluate.py

# Predict on new text
python predict.py --text "The flight was delayed by 3 hours and staff were unhelpful"
```

---

## Key Concepts Explained

### What is BERT?
BERT (Bidirectional Encoder Representations from Transformers) is a transformer
model pre-trained by Google on 3.3B words. "Bidirectional" means it reads text
left-to-right AND right-to-left simultaneously, giving it rich contextual understanding.

### What is Fine-tuning?
BERT's weights encode general language patterns. Fine-tuning adds a task-specific
classification head on top and continues training on your labelled data. The base
weights update slightly (they don't start from zero) — this is why fine-tuning
needs far less data than training from scratch.

### What is Tokenisation?
BERT cannot read raw text. The tokeniser converts text into integer token IDs:
    "The flight was delayed" → [101, 1996, 3462, 2001, 9352, 102]
Special tokens: [CLS] (101) = start, [SEP] (102) = end.
The [CLS] token's final hidden state is used as the sentence representation
for classification.

### Attention Mechanism
BERT uses self-attention: for each token, it computes a weighted sum over
all other tokens. This lets it understand "bank" differently in "river bank"
vs "savings bank".

### How to Explain in an Interview
> "I fine-tuned BERT for a text classification task using Hugging Face Transformers.
> The key insight is that BERT's pre-trained weights already encode rich language
> understanding, so fine-tuning on even a few thousand labelled examples produces
> strong results. I implemented the full pipeline: custom PyTorch Dataset with
> BERT tokenisation, a classification head on top of the [CLS] token embedding,
> a training loop with AdamW optimiser and linear warmup scheduling, and evaluation
> using weighted F1 score. I also implemented early stopping to prevent overfitting
> and tracked experiments with loss and F1 curves across epochs."
