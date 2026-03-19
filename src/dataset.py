"""
dataset.py
----------
Custom PyTorch Dataset that loads CSV data, tokenises text using the
BERT tokeniser, and returns tensors ready for model input.

How BERT tokenisation works:
    Raw text:     "The flight was delayed"
    Tokens:       ['[CLS]', 'the', 'flight', 'was', 'delayed', '[SEP]']
    Input IDs:    [101, 1996, 3462, 2001, 9352, 102]
    Attention mask: [1, 1, 1, 1, 1, 1]  ← 1 = real token, 0 = padding
    Token type IDs: [0, 0, 0, 0, 0, 0]  ← 0 = sentence A (single sentence task)

All sequences are padded / truncated to max_length so they can be
batched together efficiently.
"""

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer
from typing import Dict, Optional


class TextClassificationDataset(Dataset):
    """
    PyTorch Dataset for BERT text classification.

    Args:
        texts:      List of raw text strings.
        labels:     List of integer class labels (same length as texts).
        tokenizer:  Loaded BertTokenizer instance.
        max_length: Maximum token sequence length (BERT max = 512).
    """

    def __init__(
        self,
        texts: list,
        labels: list,
        tokenizer: BertTokenizer,
        max_length: int = 128,
    ):
        self.texts     = texts
        self.labels    = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Tokenise one text sample and return a dict of tensors.

        The tokeniser handles:
        - Adding [CLS] at the start and [SEP] at the end
        - Padding shorter sequences with zeros up to max_length
        - Truncating sequences longer than max_length
        - Building attention_mask (1=real, 0=padding)

        Returns dict with keys:
            input_ids       : token integer IDs          shape (max_length,)
            attention_mask  : 1 for real tokens, 0 for padding  shape (max_length,)
            token_type_ids  : sentence A/B indicator (0 for single sentence)
            labels          : integer class label        shape ()
        """
        text  = str(self.texts[idx])
        label = int(self.labels[idx])

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",       # pad to max_length
            truncation=True,            # truncate if longer
            return_tensors="pt",        # return PyTorch tensors
            return_token_type_ids=True,
            return_attention_mask=True,
        )

        return {
            "input_ids":      encoding["input_ids"].squeeze(0),        # (max_length,)
            "attention_mask": encoding["attention_mask"].squeeze(0),    # (max_length,)
            "token_type_ids": encoding["token_type_ids"].squeeze(0),   # (max_length,)
            "labels":         torch.tensor(label, dtype=torch.long),   # scalar
        }


def load_dataset_from_csv(
    csv_path: str,
    tokenizer: BertTokenizer,
    max_length: int = 128,
    text_col: str = "text",
    label_col: str = "label",
) -> TextClassificationDataset:
    """
    Load a CSV file and return a TextClassificationDataset.

    Expected CSV columns: text (str), label (int 0..N-1)

    Args:
        csv_path:   Path to the CSV file.
        tokenizer:  Loaded BertTokenizer.
        max_length: Max token sequence length.
        text_col:   Column name for text.
        label_col:  Column name for label.

    Returns:
        TextClassificationDataset ready for DataLoader.
    """
    df = pd.read_csv(csv_path)
    print(f"  Loaded {len(df)} rows from '{csv_path}'")

    texts  = df[text_col].tolist()
    labels = df[label_col].tolist()

    return TextClassificationDataset(texts, labels, tokenizer, max_length)


def build_dataloaders(
    train_path: str,
    val_path: str,
    test_path: str,
    tokenizer: BertTokenizer,
    batch_size: int = 16,
    max_length: int = 128,
) -> Dict[str, DataLoader]:
    """
    Build train, val, and test DataLoaders from CSV files.

    DataLoader batches individual dataset items together and
    optionally shuffles the training data each epoch.

    Args:
        train_path, val_path, test_path: Paths to CSV files.
        tokenizer:   Loaded BertTokenizer.
        batch_size:  Number of samples per batch.
        max_length:  Max token sequence length.

    Returns:
        Dict with keys "train", "val", "test" → DataLoader objects.
    """
    print("Loading datasets...")

    train_ds = load_dataset_from_csv(train_path, tokenizer, max_length)
    val_ds   = load_dataset_from_csv(val_path,   tokenizer, max_length)
    test_ds  = load_dataset_from_csv(test_path,  tokenizer, max_length)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,           # shuffle training data each epoch
        num_workers=0,          # 0 = load in main process (safe on all OS)
        pin_memory=True,        # faster GPU transfer if using CUDA
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,          # never shuffle val/test
        num_workers=0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    print(f"\nDataLoader summary:")
    print(f"  Train: {len(train_ds)} samples | {len(train_loader)} batches")
    print(f"  Val:   {len(val_ds)} samples | {len(val_loader)} batches")
    print(f"  Test:  {len(test_ds)} samples | {len(test_loader)} batches")

    return {"train": train_loader, "val": val_loader, "test": test_loader}
