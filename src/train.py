import argparse
import json
import torch
from pathlib import Path
from transformers import (
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    get_scheduler,
)
from torch.optim import AdamW
from tqdm.auto import tqdm

from .config import BASE_MODEL_NAME, MODELS_DIR, TRAIN_PARAMS
from .data_loader import get_dataloader
from .evaluate import compute_metrics


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, tokenizer = get_dataloader(
        split="train",
        batch_size=args.batch_size,
        max_length=args.max_length,
        doc_stride=args.doc_stride,
    )
    eval_loader, _ = get_dataloader(
        split="validation",
        batch_size=args.batch_size,
        max_length=args.max_length,
        doc_stride=args.doc_stride,
    )

    model = AutoModelForQuestionAnswering.from_pretrained(args.model_name)
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    num_training_steps = len(train_loader) * args.num_epochs
    lr_scheduler = get_scheduler(
        "linear",
        optimizer=optimizer,
        num_warmup_steps=0,
        num_training_steps=num_training_steps,
    )

    progress_bar = tqdm(range(num_training_steps))
    global_step = 0
    best_f1 = 0.0

    for epoch in range(args.num_epochs):
        model.train()
        total_train_loss = 0

        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            total_train_loss += loss.item()

            loss.backward()
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
            progress_bar.update(1)
            global_step += 1

        avg_train_loss = total_train_loss / len(train_loader)
        print(f"\nEpoch {epoch + 1}/{args.num_epochs}")
        print(f"Average training loss: {avg_train_loss:.4f}")

        model.eval()
        all_logits = []
        for batch in eval_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.no_grad():
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                )
            all_logits.append((outputs.start_logits.cpu(), outputs.end_logits.cpu()))

        metrics = compute_metrics(all_logits, eval_loader, tokenizer)
        print(f"Validation EM: {metrics['exact_match']:.2f}%")
        print(f"Validation F1: {metrics['f1']:.2f}%")
        print(f"Has answer EM: {metrics['has_answer_em']:.2f}%")
        print(f"No answer EM: {metrics['no_answer_em']:.2f}%")

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            save_dir = MODELS_DIR / f"indobert-qa-epoch-{epoch + 1}"
            save_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(save_dir))
            tokenizer.save_pretrained(str(save_dir))
            print(f"Model saved to {save_dir}")

    print(f"\nBest validation F1: {best_f1:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default=BASE_MODEL_NAME)
    parser.add_argument("--learning_rate", type=float, default=TRAIN_PARAMS["learning_rate"])
    parser.add_argument("--batch_size", type=int, default=TRAIN_PARAMS["batch_size"])
    parser.add_argument("--num_epochs", type=int, default=TRAIN_PARAMS["num_epochs"])
    parser.add_argument("--weight_decay", type=float, default=TRAIN_PARAMS["weight_decay"])
    parser.add_argument("--max_length", type=int, default=TRAIN_PARAMS["max_length"])
    parser.add_argument("--doc_stride", type=int, default=TRAIN_PARAMS["doc_stride"])
    args = parser.parse_args()
    train(args)
