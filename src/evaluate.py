import collections
import torch
import numpy as np
from transformers import AutoTokenizer

from .config import BASE_MODEL_NAME


def compute_metrics(all_logits, dataloader, tokenizer):
    start_logits_list = []
    end_logits_list = []
    for start_logits, end_logits in all_logits:
        start_logits_list.append(start_logits)
        end_logits_list.append(end_logits)

    start_logits = torch.cat(start_logits_list, dim=0)
    end_logits = torch.cat(end_logits_list, dim=0)

    predicted_spans = []
    for i in range(start_logits.shape[0]):
        start_idx = torch.argmax(start_logits[i]).item()
        end_idx = torch.argmax(end_logits[i]).item()
        if end_idx < start_idx:
            end_idx = start_idx
        predicted_spans.append((start_idx, end_idx))

    exact_matches = []
    f1_scores = []
    has_answer_ems = []
    no_answer_ems = []
    has_answer_f1s = []
    no_answer_f1s = []

    for i, (pred_start, pred_end) in enumerate(predicted_spans):
        batch = dataloader.dataset[i]
        true_start = batch["start_positions"].item()
        true_end = batch["end_positions"].item()
        input_ids = batch["input_ids"].tolist()

        cls_index = input_ids.index(tokenizer.cls_token_id)

        is_unanswerable = (true_start == cls_index and true_end == cls_index)

        pred_unanswerable = (pred_start == cls_index and pred_end == cls_index)

        if is_unanswerable and pred_unanswerable:
            exact_matches.append(1)
            f1_scores.append(1.0)
            no_answer_ems.append(1)
            no_answer_f1s.append(1.0)
        elif is_unanswerable and not pred_unanswerable:
            exact_matches.append(0)
            f1_scores.append(0.0)
            no_answer_ems.append(0)
            no_answer_f1s.append(0.0)
        elif not is_unanswerable and pred_unanswerable:
            exact_matches.append(0)
            f1_scores.append(0.0)
            has_answer_ems.append(0)
            has_answer_f1s.append(0.0)
        else:
            pred_tokens = set(range(pred_start, pred_end + 1))
            true_tokens = set(range(true_start, true_end + 1))

            em = 1 if pred_tokens == true_tokens else 0
            exact_matches.append(em)
            has_answer_ems.append(em)

            intersection = pred_tokens & true_tokens
            precision = len(intersection) / len(pred_tokens) if pred_tokens else 0
            recall = len(intersection) / len(true_tokens) if true_tokens else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            f1_scores.append(f1)
            has_answer_f1s.append(f1)

    exact_match = np.mean(exact_matches) * 100
    f1 = np.mean(f1_scores) * 100
    has_answer_em = np.mean(has_answer_ems) * 100 if has_answer_ems else 0
    no_answer_em = np.mean(no_answer_ems) * 100 if no_answer_ems else 0

    return {
        "exact_match": exact_match,
        "f1": f1,
        "has_answer_em": has_answer_em,
        "no_answer_em": no_answer_em,
    }


def evaluate_from_checkpoint(model_path, split="test"):
    from datasets import load_dataset
    from transformers import AutoModelForQuestionAnswering
    from torch.utils.data import DataLoader
    from .data_loader import prepare_train_features
    from .config import DATASET_NAME

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForQuestionAnswering.from_pretrained(model_path)
    model.to(device)
    model.eval()

    dataset = load_dataset(DATASET_NAME, split=split)
    tokenized = dataset.map(
        lambda x: prepare_train_features(x, tokenizer),
        batched=True,
        remove_columns=dataset.column_names,
    )
    tokenized.set_format("torch", columns=["input_ids", "attention_mask", "start_positions", "end_positions"])
    loader = DataLoader(tokenized, batch_size=16)

    all_logits = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad():
            outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        all_logits.append((outputs.start_logits.cpu(), outputs.end_logits.cpu()))

    return compute_metrics(all_logits, loader, tokenizer)
