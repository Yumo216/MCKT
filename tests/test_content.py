import json
import sys
from types import SimpleNamespace

import pytest
import torch

from content.Content_Embedder import encode_questions, load_content, main


def test_offline_pooling(tmp_path):
    def tokenizer(texts, **options):
        assert texts == ["one", "two"]
        assert options["return_overflowing_tokens"] and options["return_special_tokens_mask"]
        # The first question spans two windows with different subword counts.
        return {
            "input_ids": torch.tensor([[99, 1, 2, 99], [99, 6, 99, 88], [99, 4, 99, 88]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0], [1, 1, 1, 0]]),
            "special_tokens_mask": torch.tensor([[1, 0, 0, 1], [1, 0, 1, 0], [1, 0, 1, 0]]),
            "overflow_to_sample_mapping": torch.tensor([0, 0, 1]),
        }

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(768))

        def forward(self, input_ids, attention_mask):
            assert not self.training and not torch.is_grad_enabled()
            assert not self.weight.requires_grad
            return SimpleNamespace(last_hidden_state=input_ids.unsqueeze(-1) * self.weight)

    vectors = encode_questions({"2": "two", "0": {"content": "one"}}, tokenizer, Encoder())
    assert vectors == {"0": [3.] * 768, "2": [4.] * 768}
    path = tmp_path / "vectors.json"
    path.write_text(json.dumps(vectors))
    table = load_content(path, 3, id_base=0, required_ids={1, 3})
    assert table.shape == (4, 768) and table.dtype == torch.float32
    assert table[:, 0].tolist() == [0, 3, 0, 4]
    with pytest.raises(ValueError, match="Missing content"):
        load_content(path, 3, id_base=0)


def test_one_based_unsorted_keys(tmp_path):
    path = tmp_path / "vectors.json"
    path.write_text(json.dumps({"2": [42] * 768, "1": [7] * 768}))
    table = load_content(path, 2, id_base=1)
    assert table[:, 0].tolist() == [0, 7, 42]
    with pytest.raises(ValueError, match="outside vocabulary"):
        load_content(path, 2, id_base=0)


@pytest.mark.parametrize("text, message", [
    ('{"1": [], "1": []}', "Duplicate"),
    ('{"1": [1, 2]}', "768"),
    (json.dumps({"1": [float("nan")] * 768}), "Non-finite"),
])
def test_reject_malformed_vectors(tmp_path, text, message):
    path = tmp_path / "vectors.json"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        load_content(path, 1, id_base=1)


def test_cli_preserves_existing_vectors(tmp_path, monkeypatch):
    path = tmp_path / "vectors.json"
    path.write_text("original")
    monkeypatch.setattr(sys, "argv", ["embed", "input", str(path), "--model-dir", "local"])
    with pytest.raises(SystemExit):
        main()
    assert path.read_text() == "original"
