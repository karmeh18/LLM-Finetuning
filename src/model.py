"""
model.py
--------
BERT model with a classification head for text categorisation.

Architecture:
    Input tokens
         │
         ▼
    BERT Encoder (12 transformer layers)
         │
         ▼
    [CLS] token hidden state  (shape: batch_size × 768)
         │
         ▼
    Dropout (regularisation, prevents overfitting)
         │
         ▼
    Linear layer  (768 → num_labels)
         │
         ▼
    Logits  (shape: batch_size × num_labels)
         │
         ▼
    CrossEntropyLoss / Softmax → predicted class

Why [CLS]?
    BERT's first token is always [CLS] (classification token).
    After passing through all 12 attention layers, this token's
    hidden state aggregates information from the entire sequence,
    making it the ideal representation for sentence-level tasks.

Why Dropout?
    During training, randomly zeroes 10–30% of neuron activations.
    Forces the network not to rely on any single feature path.
    Turned off automatically during model.eval() calls.
"""

import os
import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer, BertConfig
from typing import Optional, Dict, Tuple


class BertClassifier(nn.Module):
    """
    BERT + linear classification head.

    Args:
        model_name:  Hugging Face model ID (e.g. 'bert-base-uncased').
        num_labels:  Number of output classes.
        dropout_prob: Dropout probability (0.1–0.3 typical).
        freeze_bert: If True, freeze BERT weights and only train the head.
                     Useful for very small datasets or quick experiments.
    """

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        num_labels: int = 4,
        dropout_prob: float = 0.1,
        freeze_bert: bool = False,
    ):
        super(BertClassifier, self).__init__()

        self.num_labels = num_labels
        self.model_name = model_name

        # Load pre-trained BERT encoder
        # Downloads ~440MB on first run, cached for future runs
        self.bert = BertModel.from_pretrained(model_name)

        # Freeze BERT weights if requested
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
            print("BERT weights frozen — only training classification head.")

        # Dropout for regularisation
        self.dropout = nn.Dropout(p=dropout_prob)

        # Classification head: maps 768-dim CLS vector → num_labels logits
        # bert-base hidden size = 768; bert-large = 1024
        hidden_size = self.bert.config.hidden_size
        self.classifier = nn.Linear(hidden_size, num_labels)

        # Initialise classifier weights (Xavier uniform — standard practice)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through BERT + classification head.

        Args:
            input_ids:      Token IDs          (batch_size, seq_len)
            attention_mask: Real token mask    (batch_size, seq_len)
            token_type_ids: Sentence A/B mask  (batch_size, seq_len)
            labels:         Ground truth labels (batch_size,) — optional.
                            If provided, loss is computed and returned.

        Returns:
            Dict containing:
                logits: Raw class scores before softmax  (batch_size, num_labels)
                loss:   CrossEntropyLoss (only if labels provided)
        """
        # Pass input through all 12 BERT transformer layers
        bert_output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )

        # Extract [CLS] token hidden state: first token of last layer
        # Shape: (batch_size, 768)
        cls_output = bert_output.last_hidden_state[:, 0, :]

        # Apply dropout
        cls_output = self.dropout(cls_output)

        # Project to class logits
        # Shape: (batch_size, num_labels)
        logits = self.classifier(cls_output)

        result = {"logits": logits}

        # Compute loss if labels are provided (training / validation)
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(logits, labels)
            result["loss"] = loss

        return result

    def predict_proba(self, logits: torch.Tensor) -> torch.Tensor:
        """Convert raw logits to class probabilities via softmax."""
        return torch.softmax(logits, dim=-1)

    def predict_class(self, logits: torch.Tensor) -> torch.Tensor:
        """Return the class index with the highest logit score."""
        return torch.argmax(logits, dim=-1)

    def save(self, save_dir: str) -> None:
        """Save model weights and tokeniser to disk."""
        os.makedirs(save_dir, exist_ok=True)
        # Save BERT weights + classifier head
        torch.save(self.state_dict(), os.path.join(save_dir, "model.pt"))
        # Save BERT config so we can reconstruct the architecture
        self.bert.config.save_pretrained(save_dir)
        print(f"Model saved to '{save_dir}'")

    @classmethod
    def load(
        cls,
        save_dir: str,
        num_labels: int,
        device: torch.device,
    ) -> "BertClassifier":
        """Load a previously saved model from disk."""
        config    = BertConfig.from_pretrained(save_dir)
        model     = cls(model_name=config.name_or_path, num_labels=num_labels)
        state_dict = torch.load(
            os.path.join(save_dir, "model.pt"),
            map_location=device,
        )
        model.load_state_dict(state_dict)
        model.to(device)
        print(f"Model loaded from '{save_dir}'")
        return model


def build_model_and_tokenizer(
    model_name: str = "bert-base-uncased",
    num_labels: int = 4,
    dropout_prob: float = 0.1,
) -> Tuple[BertClassifier, BertTokenizer]:
    """
    Convenience function: initialise both model and matching tokeniser.

    The tokeniser MUST match the model — bert-base-uncased tokeniser
    uses lowercase and a specific vocabulary of ~30,000 subword tokens.

    Returns:
        (BertClassifier, BertTokenizer) tuple.
    """
    print(f"Loading tokeniser: {model_name}")
    tokenizer = BertTokenizer.from_pretrained(model_name)

    print(f"Loading model: {model_name}  ({num_labels} labels)")
    model = BertClassifier(
        model_name=model_name,
        num_labels=num_labels,
        dropout_prob=dropout_prob,
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable    = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters:     {total_params:,}")
    print(f"Trainable parameters: {trainable:,}")

    return model, tokenizer
