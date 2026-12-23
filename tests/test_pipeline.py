"""Exercise both complete training paths without real students or downloaded weights."""

import csv
import json
import math

import pytest
import torch

from KTDataset.XES3G5M.preprocess import process_knowledge_tracing_csv
from KnowledgeTracing.Constant import Constants as C
from KnowledgeTracing.data.dataloader import getDataLoader
from KnowledgeTracing.evaluation.main import parse_args, run


def make_data(tmp_path):
    source = tmp_path / "records.csv"
    with source.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["uid", "questions", "concepts", "responses"])
        # Each student has two fragments. The first question has two concepts.
        for _ in range(2):
            for i in range(15):
                writer.writerow([i, "0,1,2", "1_3,2,3", "0,1,0" if i % 2 else "1,0,1"])
    path, _ = process_knowledge_tracing_csv(source, tmp_path / "all.csv")
    return path


def test_fragments_with_an_adjacent_id_file_are_joined_before_splitting(tmp_path):
    path = make_data(tmp_path)
    train, val, test, _ = getDataLoader(4, 3, 6, train_path=path, id_base=0)
    assert [len(part.dataset) for part in (train, val, test)] == [10, 2, 3]
    assert train.dataset[0, :, 0].tolist() == [1, 2, 3, 1, 2, 3]


@pytest.mark.parametrize("name", ["mkt", "mckt"])
def test_train_validate_restore_and_test(tmp_path, monkeypatch, name):
    monkeypatch.setattr(C, "EMB_DIM", 8)
    monkeypatch.setattr(C, "d_state", 4)
    path = make_data(tmp_path)
    if name == "mckt":
        table = {str(q): [q + 0.1] * 768 for q in range(3)}
        (tmp_path / "qid2content_emb.json").write_text(json.dumps(table))
    target = tmp_path / "best.pt"
    cli = ["--data", str(path), "--dataset", "XES3G5M", "--model", name,
           "--device", "cpu", "--num-questions", "3", "--batch-size", "4",
           "--max-step", "7", "--epochs", "2", "--checkpoint", str(target)]
    metrics = run(parse_args(cli))
    assert metrics["count"] == 15 and all(math.isfinite(v) for v in metrics.values())
    saved = torch.load(target, map_location="cpu", weights_only=True)
    assert saved["model"] == name and 1 <= saved["best_epoch"] <= 2
    assert "question_difficulty" in saved["state_dict"]
    assert "ques_cont" not in saved["state_dict"]
    with pytest.raises(SystemExit):
        parse_args(cli)
