"""
predict.py
----------
Run inference on new text using a fine-tuned BERT model.

Usage:
    # Single prediction
    python predict.py --text "My flight was delayed by 3 hours and no one helped"

    # Interactive mode
    python predict.py --interactive

    # Batch predictions from a text file (one sentence per line)
    python predict.py --file my_texts.txt
"""

import argparse
import torch
from transformers import BertTokenizer
from src.model import BertClassifier
from src.utils import get_device

LABEL_NAMES = {
    0: "Complaint",
    1: "Compliment",
    2: "Enquiry",
    3: "Suggestion",
}

MODEL_DIR   = "outputs/best_model"
MODEL_NAME  = "bert-base-uncased"
NUM_LABELS  = 4
MAX_LENGTH  = 128


def load_model_and_tokenizer(model_dir: str, device: torch.device):
    """Load saved fine-tuned model and matching tokeniser."""
    import os
    if not os.path.exists(model_dir):
        raise FileNotFoundError(
            f"No saved model at '{model_dir}'. Run train.py first."
        )
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    model     = BertClassifier.load(model_dir, NUM_LABELS, device)
    model.eval()
    return model, tokenizer


def predict_single(
    text: str,
    model: BertClassifier,
    tokenizer: BertTokenizer,
    device: torch.device,
    max_length: int = MAX_LENGTH,
) -> dict:
    """
    Predict the class of a single text string.

    Returns:
        Dict with predicted_class, confidence, and all class probabilities.
    """
    # Tokenise
    encoding = tokenizer(
        text,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )

    input_ids      = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)
    token_type_ids = encoding["token_type_ids"].to(device)

    # Inference (no gradient computation needed)
    with torch.no_grad():
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )

    logits       = output["logits"]
    probs        = model.predict_proba(logits).squeeze(0).cpu().numpy()
    pred_class   = int(probs.argmax())
    confidence   = float(probs.max())

    return {
        "text":            text,
        "predicted_class": pred_class,
        "predicted_label": LABEL_NAMES[pred_class],
        "confidence":      round(confidence, 4),
        "probabilities": {
            LABEL_NAMES[i]: round(float(probs[i]), 4)
            for i in range(len(probs))
        },
    }


def print_prediction(result: dict) -> None:
    """Pretty print a single prediction result."""
    print(f"\nText:       {result['text'][:100]}...")
    print(f"Prediction: {result['predicted_label']}  "
          f"(confidence: {result['confidence']:.1%})")
    print("Probabilities:")
    for label, prob in result["probabilities"].items():
        bar = "█" * int(prob * 30)
        print(f"  {label:<15} {prob:.3f}  {bar}")


def main():
    parser = argparse.ArgumentParser(description="Predict text class with fine-tuned BERT")
    parser.add_argument("--text",        type=str, default=None, help="Text to classify")
    parser.add_argument("--file",        type=str, default=None, help="File with texts (one per line)")
    parser.add_argument("--interactive", action="store_true",    help="Interactive mode")
    parser.add_argument("--model_dir",   type=str, default=MODEL_DIR)
    args = parser.parse_args()

    device = get_device()
    model, tokenizer = load_model_and_tokenizer(args.model_dir, device)

    if args.text:
        result = predict_single(args.text, model, tokenizer, device)
        print_prediction(result)

    elif args.file:
        with open(args.file) as f:
            texts = [line.strip() for line in f if line.strip()]
        for text in texts:
            result = predict_single(text, model, tokenizer, device)
            print_prediction(result)

    elif args.interactive:
        print("\nInteractive mode — type 'exit' to quit")
        while True:
            text = input("\nEnter text: ").strip()
            if text.lower() in ("exit", "quit", "q"):
                break
            if text:
                result = predict_single(text, model, tokenizer, device)
                print_prediction(result)

    else:
        # Demo predictions
        demo_texts = [
            "My baggage was lost and no one at the counter would help me.",
            "The crew was absolutely fantastic — best flight I have ever taken!",
            "Can you tell me the check-in deadline for international flights?",
            "It would be great if you added dark mode to the mobile app.",
        ]
        print("\nRunning demo predictions...\n")
        for text in demo_texts:
            result = predict_single(text, model, tokenizer, device)
            print_prediction(result)


if __name__ == "__main__":
    main()
