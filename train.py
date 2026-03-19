"""
train.py
--------
Main script to fine-tune BERT on the text classification dataset.

Usage:
    # Basic run (3 epochs, batch size 16)
    python train.py

    # Custom settings
    python train.py --epochs 5 --batch_size 32 --lr 3e-5

    # Freeze BERT, only train the classification head
    python train.py --freeze_bert --epochs 10

    # Use a different BERT variant
    python train.py --model_name bert-base-multilingual-cased

Run this AFTER generating data:
    python data/generate_sample_data.py
"""

import argparse
import os
from src.utils import set_seed, get_device, setup_logging
from src.model import build_model_and_tokenizer
from src.dataset import build_dataloaders
from src.trainer import Trainer


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune BERT for text classification")

    parser.add_argument("--model_name",  type=str,   default="bert-base-uncased",
                        help="Hugging Face model name (default: bert-base-uncased)")
    parser.add_argument("--num_labels",  type=int,   default=4,
                        help="Number of output classes (default: 4)")
    parser.add_argument("--epochs",      type=int,   default=3,
                        help="Max training epochs (default: 3)")
    parser.add_argument("--batch_size",  type=int,   default=16,
                        help="Batch size (default: 16; reduce to 8 if OOM)")
    parser.add_argument("--lr",          type=float, default=2e-5,
                        help="Peak learning rate (default: 2e-5)")
    parser.add_argument("--max_length",  type=int,   default=128,
                        help="Max token sequence length (default: 128)")
    parser.add_argument("--patience",    type=int,   default=3,
                        help="Early stopping patience (default: 3)")
    parser.add_argument("--weight_decay",type=float, default=0.01,
                        help="AdamW weight decay (default: 0.01)")
    parser.add_argument("--dropout",     type=float, default=0.1,
                        help="Dropout probability (default: 0.1)")
    parser.add_argument("--seed",        type=int,   default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--freeze_bert", action="store_true",
                        help="Freeze BERT weights, train only the classifier head")
    parser.add_argument("--output_dir",  type=str,   default="outputs",
                        help="Directory for saving model and plots (default: outputs/)")
    parser.add_argument("--data_dir",    type=str,   default="data",
                        help="Directory containing train/val/test CSV files")

    return parser.parse_args()


def main():
    args   = parse_args()
    logger = setup_logging()
    set_seed(args.seed)
    device = get_device()

    logger.info("=" * 60)
    logger.info("BERT Fine-tuning — Text Classification")
    logger.info("=" * 60)
    logger.info(f"Model:       {args.model_name}")
    logger.info(f"Labels:      {args.num_labels}")
    logger.info(f"Epochs:      {args.epochs}  (max)")
    logger.info(f"Batch size:  {args.batch_size}")
    logger.info(f"LR:          {args.lr}")
    logger.info(f"Max length:  {args.max_length}")
    logger.info(f"Device:      {device}")
    logger.info(f"Freeze BERT: {args.freeze_bert}")

    # 1. Build model and tokeniser
    model, tokenizer = build_model_and_tokenizer(
        model_name=args.model_name,
        num_labels=args.num_labels,
        dropout_prob=args.dropout,
    )

    if args.freeze_bert:
        for param in model.bert.parameters():
            param.requires_grad = False

    # 2. Load data
    train_path = os.path.join(args.data_dir, "train.csv")
    val_path   = os.path.join(args.data_dir, "val.csv")
    test_path  = os.path.join(args.data_dir, "test.csv")

    for p in [train_path, val_path, test_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"'{p}' not found. Run:  python data/generate_sample_data.py"
            )

    loaders = build_dataloaders(
        train_path=train_path,
        val_path=val_path,
        test_path=test_path,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )

    # 3. Train
    trainer = Trainer(
        model=model,
        device=device,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        output_dir=args.output_dir,
    )

    history = trainer.train(
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        num_epochs=args.epochs,
        patience=args.patience,
    )

    logger.info(f"\nFinal Best Val F1: {history['best_f1']:.4f}")
    logger.info(f"Run 'python evaluate.py' to evaluate on the held-out test set.")


if __name__ == "__main__":
    main()
