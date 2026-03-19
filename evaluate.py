"""
evaluate.py
-----------
Evaluate the fine-tuned model on the held-out test set.
Produces accuracy, F1 scores, classification report, and confusion matrix.

Run AFTER training:
    python train.py
    python evaluate.py
"""

import os
import torch
from transformers import BertTokenizer
from src.model import BertClassifier
from src.dataset import load_dataset_from_csv
from src.metrics import (
    compute_metrics,
    print_classification_report,
    plot_confusion_matrix,
)
from src.utils import get_device
from torch.utils.data import DataLoader

LABEL_NAMES = {0: "Complaint", 1: "Compliment", 2: "Enquiry", 3: "Suggestion"}
MODEL_DIR   = "outputs/best_model"
TEST_PATH   = "data/test.csv"
MODEL_NAME  = "bert-base-uncased"
NUM_LABELS  = 4
BATCH_SIZE  = 16
MAX_LENGTH  = 128


def main():
    device    = get_device()
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

    if not os.path.exists(MODEL_DIR):
        raise FileNotFoundError(
            f"No saved model at '{MODEL_DIR}'. Run: python train.py"
        )
    if not os.path.exists(TEST_PATH):
        raise FileNotFoundError(
            f"No test data at '{TEST_PATH}'. Run: python data/generate_sample_data.py"
        )

    print("Loading best model...")
    model = BertClassifier.load(MODEL_DIR, NUM_LABELS, device)
    model.eval()

    print("Loading test dataset...")
    test_ds = load_dataset_from_csv(TEST_PATH, tokenizer, MAX_LENGTH)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    print(f"\nEvaluating on {len(test_ds)} test samples...\n")

    all_preds  = []
    all_labels = []

    with torch.no_grad():
        for batch in test_loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels         = batch["labels"].to(device)

            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            preds = model.predict_class(output["logits"])
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    # Metrics
    metrics = compute_metrics(all_labels, all_preds, LABEL_NAMES)

    print("=" * 50)
    print("TEST SET RESULTS")
    print("=" * 50)
    print(f"Accuracy:    {metrics['accuracy']:.4f}  ({metrics['accuracy']:.1%})")
    print(f"F1 Weighted: {metrics['f1_weighted']:.4f}")
    print(f"F1 Macro:    {metrics['f1_macro']:.4f}")
    print("\nPer-class F1:")
    for cls, f1 in metrics["per_class_f1"].items():
        print(f"  {cls:<15} {f1:.4f}")

    print_classification_report(all_labels, all_preds, LABEL_NAMES)

    # Confusion matrix
    os.makedirs("outputs", exist_ok=True)
    plot_confusion_matrix(
        all_labels, all_preds, LABEL_NAMES,
        save_path="outputs/confusion_matrix.png",
        title="Test Set",
    )

    print("\nEvaluation complete.")
    print("Confusion matrix saved to: outputs/confusion_matrix.png")


if __name__ == "__main__":
    main()
