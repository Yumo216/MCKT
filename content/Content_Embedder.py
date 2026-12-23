"""Offline RoBERTa-base mean pooling for the content-aware KT input.

Supply English text keyed by the original exercise IDs. XES3G5M and Junyi
must be translated beforehand. No text is sent to a translation service.
"""

import argparse
import json
from pathlib import Path

import torch


CONTENT_DIM = 768


def _unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key in exercise data")
    return result


def _read_by_id(path):
    with open(path, encoding="utf-8") as stream:
        data = json.load(stream, object_pairs_hook=_unique_keys)
    if not isinstance(data, dict) or not data:
        raise ValueError("Expected a nonempty JSON object keyed by exercise ID")
    for key in data:
        if not key.isdecimal() or str(int(key)) != key:
            raise ValueError(f"Invalid exercise ID {key!r}")
    return data


def load_content(path, num_questions, id_base, *, required_ids=None):
    """Return [Q+1, 768] with zero padding. required_ids uses internal IDs 1..Q."""
    if id_base not in (0, 1) or num_questions < 1:
        raise ValueError("Expected id_base 0 or 1 and a positive vocabulary size")
    data = _read_by_id(path)
    table = torch.zeros(num_questions + 1, CONTENT_DIM, dtype=torch.float32)
    required = set(range(1, num_questions + 1) if required_ids is None
                   else map(int, required_ids))
    for key, vector in data.items():
        row = int(key) - id_base + 1
        if not 1 <= row <= num_questions:
            raise ValueError(f"Exercise {key} outside vocabulary for id_base={id_base}")
        if (not isinstance(vector, list) or len(vector) != CONTENT_DIM
                or not all(type(value) in (float, int) for value in vector)):
            raise ValueError(f"Exercise {key} requires a vector of {CONTENT_DIM} numbers")
        table[row] = torch.tensor(vector, dtype=torch.float32)
        required.discard(row)
    if required:
        missing = [row + id_base - 1 for row in sorted(required)[:10]]
        raise ValueError(f"Missing content for {len(required)} exercises, including {missing}")
    if not torch.isfinite(table).all():
        raise ValueError("Non-finite values in content embeddings")
    return table


@torch.no_grad()
def encode_questions(questions, tokenizer, model, batch_size=32, device="cpu"):
    """Mean over text subwords only, keeping each question's original ID."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    model.to(device).eval().requires_grad_(False)
    keys = sorted(questions, key=int)
    result = {}
    for start in range(0, len(keys), batch_size):
        batch = keys[start:start + batch_size]
        texts = []
        for key in batch:
            record = questions[key]
            text = record.get("content") if isinstance(record, dict) else record
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Missing English text for exercise {key}")
            texts.append(text)

        # Non-overlapping windows preserve all subwords in long exercises.
        tokens = tokenizer(texts, return_tensors="pt", padding=True, truncation=True,
                           max_length=512, return_special_tokens_mask=True,
                           return_overflowing_tokens=True)
        owner = tokens.pop("overflow_to_sample_mapping")
        special = tokens.pop("special_tokens_mask").bool()
        valid = tokens["attention_mask"].bool() & ~special
        hidden = model(**{k: v.to(device) for k, v in tokens.items()}).last_hidden_state
        if hidden.size(-1) != CONTENT_DIM:
            raise ValueError("Expected RoBERTa-base hidden states of size 768")
        sums = (hidden.float() * valid.to(device).unsqueeze(-1)).sum(1).cpu()
        totals = torch.zeros(len(batch), CONTENT_DIM).index_add_(0, owner, sums)
        counts = torch.zeros(len(batch), dtype=torch.long).index_add_(0, owner, valid.sum(1))
        if (counts == 0).any():
            raise ValueError("An exercise has no valid text tokens")
        pooled = totals / counts[:, None]
        if not torch.isfinite(pooled).all():
            raise ValueError("Non-finite content embedding")
        result.update(zip(batch, pooled.tolist()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help='JSON mapping IDs to English text or {"content": "..."}')
    parser.add_argument("output", type=Path, help="New qid2content_emb.json file")
    parser.add_argument("--model-dir", required=True, help="Local RoBERTa-base directory")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")

    from transformers import RobertaModel, RobertaTokenizerFast

    questions = _read_by_id(args.input)
    tokenizer = RobertaTokenizerFast.from_pretrained(args.model_dir, local_files_only=True)
    model = RobertaModel.from_pretrained(args.model_dir, local_files_only=True)
    vectors = encode_questions(questions, tokenizer, model, args.batch_size, args.device)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(vectors, stream, allow_nan=False)


if __name__ == "__main__":
    main()
