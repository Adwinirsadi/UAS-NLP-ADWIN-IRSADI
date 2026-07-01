from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from .config import DATASET_NAME, BASE_MODEL_NAME, TRAIN_PARAMS


def load_idk_mrc(split="train"):
    dataset = load_dataset(DATASET_NAME, split=split)
    return dataset


def prepare_train_features(examples, tokenizer=None, max_length=384, doc_stride=128):
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)

    questions = [q["question"] for q in examples["qas"]]
    contexts = examples["context"]

    tokenized = tokenizer(
        questions,
        contexts,
        truncation="only_second",
        max_length=max_length,
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )

    sample_mapping = tokenized.pop("overflow_to_sample_mapping")
    offset_mapping = tokenized.pop("offset_mapping")

    tokenized["start_positions"] = []
    tokenized["end_positions"] = []

    for i, offsets in enumerate(offset_mapping):
        input_ids = tokenized["input_ids"][i]
        cls_index = input_ids.index(tokenizer.cls_token_id)
        sample_idx = sample_mapping[i]
        answers = examples["qas"][sample_idx]["answers"]
        is_impossible = examples["qas"][sample_idx]["is_impossible"]

        if len(answers) == 0 or is_impossible:
            tokenized["start_positions"].append(cls_index)
            tokenized["end_positions"].append(cls_index)
        else:
            answer = answers[0]
            start_char = answer["answer_start"]
            end_char = start_char + len(answer["text"])

            token_start = 0
            token_end = 0
            sequence_ids = tokenized.sequence_ids(i)

            idx = 0
            while sequence_ids[idx] != 1:
                idx += 1
            context_start = idx
            while sequence_ids[idx] == 1:
                idx += 1
            context_end = idx - 1

            if offsets[context_start][0] > start_char or offsets[context_end][1] < end_char:
                tokenized["start_positions"].append(cls_index)
                tokenized["end_positions"].append(cls_index)
            else:
                while token_start < len(offsets) and offsets[token_start][0] <= start_char:
                    token_start += 1
                token_start -= 1
                while token_end < len(offsets) and offsets[token_end][1] < end_char:
                    token_end += 1

                tokenized["start_positions"].append(token_start)
                tokenized["end_positions"].append(token_end)

    return tokenized


def get_dataloader(split="train", batch_size=16, max_length=384, doc_stride=128):
    dataset = load_idk_mrc(split)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)

    tokenized_dataset = dataset.map(
        lambda x: prepare_train_features(x, tokenizer, max_length, doc_stride),
        batched=True,
        remove_columns=dataset.column_names,
    )

    tokenized_dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "start_positions", "end_positions"],
    )

    dataloader = DataLoader(
        tokenized_dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
    )

    return dataloader, tokenizer
