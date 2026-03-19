"""
trainer.py
----------
Training loop for BERT fine-tuning with:
  - AdamW optimiser (weight decay regularisation)
  - Linear learning rate warmup + decay schedule
  - Early stopping (stop when val F1 stops improving)
  - Gradient clipping (prevents exploding gradients)
  - Best model checkpointing (save the best val F1 weights)

Why AdamW?
    Adam adapts the learning rate per parameter.
    AdamW fixes a bug in Adam's weight decay — it decouples L2
    regularisation from the gradient update, which works much better
    for transformers. This is the standard optimiser for fine-tuning BERT.

Why warmup?
    Starting with a high learning rate immediately can destabilise
    BERT's pre-trained weights. Warmup linearly increases LR from 0
    over the first N steps, then decays it — giving the model a
    gentle start before full-speed learning.

Why gradient clipping?
    If gradients grow very large (exploding gradients), weight updates
    become chaotic. Clipping rescales the gradient vector so its norm
    never exceeds max_grad_norm (typically 1.0).
"""

import os
import time
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from typing import List, Dict, Optional

from src.model import BertClassifier
from src.metrics import compute_metrics, plot_training_curves
from src.utils import format_time


class EarlyStopping:
    """
    Stop training when validation F1 has not improved for `patience` epochs.

    Args:
        patience:  Number of epochs to wait without improvement.
        min_delta: Minimum F1 improvement to count as "improved".
        save_path: Where to save the best model checkpoint.
    """

    def __init__(self, patience: int = 3, min_delta: float = 0.001, save_path: str = "outputs/best_model"):
        self.patience   = patience
        self.min_delta  = min_delta
        self.save_path  = save_path
        self.best_f1    = -1.0
        self.wait       = 0
        self.stopped    = False

    def step(self, val_f1: float, model: BertClassifier) -> bool:
        """
        Check if training should stop.

        Args:
            val_f1: Current epoch's validation F1.
            model:  Model to save if this is the best epoch.

        Returns:
            True if training should stop, False otherwise.
        """
        if val_f1 > self.best_f1 + self.min_delta:
            self.best_f1 = val_f1
            self.wait    = 0
            model.save(self.save_path)
            print(f"  ✓ New best F1: {val_f1:.4f} — model saved.")
        else:
            self.wait += 1
            print(f"  No improvement. Patience: {self.wait}/{self.patience}")
            if self.wait >= self.patience:
                self.stopped = True
                print(f"  Early stopping triggered after {self.patience} epochs without improvement.")

        return self.stopped


class Trainer:
    """
    Manages the full BERT fine-tuning loop.

    Args:
        model:          BertClassifier instance.
        device:         torch.device (cpu / cuda / mps).
        learning_rate:  Peak learning rate (2e-5 is standard for BERT).
        warmup_ratio:   Fraction of total steps used for LR warmup.
        weight_decay:   AdamW L2 regularisation strength.
        max_grad_norm:  Gradient clipping threshold.
        output_dir:     Directory to save checkpoints and plots.
    """

    def __init__(
        self,
        model: BertClassifier,
        device: torch.device,
        learning_rate: float = 2e-5,
        warmup_ratio: float = 0.1,
        weight_decay: float = 0.01,
        max_grad_norm: float = 1.0,
        output_dir: str = "outputs",
    ):
        self.model         = model.to(device)
        self.device        = device
        self.learning_rate = learning_rate
        self.warmup_ratio  = warmup_ratio
        self.weight_decay  = weight_decay
        self.max_grad_norm = max_grad_norm
        self.output_dir    = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # History for plotting
        self.train_losses: List[float] = []
        self.val_losses:   List[float] = []
        self.val_f1s:      List[float] = []

    def _build_optimiser_and_scheduler(
        self,
        train_loader: DataLoader,
        num_epochs: int,
    ):
        """Set up AdamW optimiser and linear warmup scheduler."""
        # Separate weight decay: apply to weight matrices, NOT to biases or LayerNorm
        # Biases and LayerNorm params are small and shouldn't be regularised
        no_decay = ["bias", "LayerNorm.weight"]
        param_groups = [
            {
                "params": [p for n, p in self.model.named_parameters()
                           if not any(nd in n for nd in no_decay)],
                "weight_decay": self.weight_decay,
            },
            {
                "params": [p for n, p in self.model.named_parameters()
                           if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]

        self.optimiser = torch.optim.AdamW(param_groups, lr=self.learning_rate)

        total_steps  = len(train_loader) * num_epochs
        warmup_steps = int(total_steps * self.warmup_ratio)

        self.scheduler = get_linear_schedule_with_warmup(
            self.optimiser,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

        print(f"Optimiser: AdamW  lr={self.learning_rate}  wd={self.weight_decay}")
        print(f"Scheduler: linear warmup ({warmup_steps} steps) → linear decay")
        print(f"Total training steps: {total_steps}")

    def _train_epoch(self, train_loader: DataLoader) -> float:
        """Run one training epoch. Returns average loss."""
        self.model.train()
        total_loss = 0.0

        for batch_idx, batch in enumerate(train_loader):
            # Move tensors to device
            input_ids      = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            token_type_ids = batch["token_type_ids"].to(self.device)
            labels         = batch["labels"].to(self.device)

            # Zero gradients from previous step
            self.optimiser.zero_grad()

            # Forward pass: compute logits and loss
            output = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                labels=labels,
            )

            loss = output["loss"]
            total_loss += loss.item()

            # Backward pass: compute gradients
            loss.backward()

            # Clip gradients to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.max_grad_norm
            )

            # Update weights
            self.optimiser.step()
            self.scheduler.step()

            if (batch_idx + 1) % 10 == 0:
                print(f"    Batch {batch_idx+1}/{len(train_loader)}  "
                      f"loss={loss.item():.4f}  "
                      f"lr={self.scheduler.get_last_lr()[0]:.2e}")

        return total_loss / len(train_loader)

    def _eval_epoch(self, data_loader: DataLoader) -> Dict:
        """Run evaluation on val or test set. Returns loss and metrics."""
        self.model.eval()
        total_loss = 0.0
        all_preds  = []
        all_labels = []

        with torch.no_grad():
            for batch in data_loader:
                input_ids      = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                token_type_ids = batch["token_type_ids"].to(self.device)
                labels         = batch["labels"].to(self.device)

                output = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    labels=labels,
                )

                total_loss += output["loss"].item()

                preds = self.model.predict_class(output["logits"])
                all_preds.extend(preds.cpu().numpy().tolist())
                all_labels.extend(labels.cpu().numpy().tolist())

        avg_loss = total_loss / len(data_loader)
        metrics  = compute_metrics(all_labels, all_preds)
        return {"loss": avg_loss, "metrics": metrics, "preds": all_preds, "labels": all_labels}

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int = 3,
        patience: int = 3,
    ) -> Dict:
        """
        Full fine-tuning loop.

        Args:
            train_loader: Training DataLoader.
            val_loader:   Validation DataLoader.
            num_epochs:   Maximum number of training epochs.
            patience:     Early stopping patience.

        Returns:
            Dict with training history (losses, F1 scores).
        """
        self._build_optimiser_and_scheduler(train_loader, num_epochs)

        checkpoint_dir = os.path.join(self.output_dir, "best_model")
        early_stopping = EarlyStopping(patience=patience, save_path=checkpoint_dir)

        print(f"\n{'='*60}")
        print(f"Starting fine-tuning: {num_epochs} epochs max")
        print(f"{'='*60}")

        for epoch in range(1, num_epochs + 1):
            epoch_start = time.time()
            print(f"\nEpoch {epoch}/{num_epochs}")
            print("-" * 40)

            # Training
            train_loss = self._train_epoch(train_loader)
            self.train_losses.append(train_loss)

            # Validation
            val_result = self._eval_epoch(val_loader)
            val_loss   = val_result["loss"]
            val_f1     = val_result["metrics"]["f1_weighted"]
            val_acc    = val_result["metrics"]["accuracy"]
            self.val_losses.append(val_loss)
            self.val_f1s.append(val_f1)

            elapsed = format_time(time.time() - epoch_start)
            print(f"\n  Epoch {epoch} Summary  [{elapsed}]")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss:   {val_loss:.4f}")
            print(f"  Val F1:     {val_f1:.4f}")
            print(f"  Val Acc:    {val_acc:.4f}")

            # Early stopping check
            if early_stopping.step(val_f1, self.model):
                print(f"\nStopping early at epoch {epoch}.")
                break

        # Save training curves
        curves_path = os.path.join(self.output_dir, "training_curves.png")
        plot_training_curves(
            self.train_losses, self.val_losses, self.val_f1s,
            save_path=curves_path,
        )

        print(f"\n{'='*60}")
        print(f"Training complete. Best Val F1: {early_stopping.best_f1:.4f}")
        print(f"Best model saved at: '{checkpoint_dir}'")
        print(f"{'='*60}")

        return {
            "train_losses": self.train_losses,
            "val_losses":   self.val_losses,
            "val_f1s":      self.val_f1s,
            "best_f1":      early_stopping.best_f1,
        }
