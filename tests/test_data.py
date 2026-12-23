"""Synthetic checks for train-only difficulty and student-isolated splits."""

import numpy as np
import pytest
import torch

from KnowledgeTracing.data.dataloader import getDataLoader
from KnowledgeTracing.data.difficulty import estimate_difficulty
from KnowledgeTracing.data.readdata import make_subsequences, read_histories


def write_history_file(tmp_path, name, histories):
    path = tmp_path / f"{name}.csv"
    ids = tmp_path / f"{name}.ids"
    with path.open("w", encoding="utf-8") as data, ids.open("w", encoding="utf-8") as keys:
        for sid, q, r in histories:
            data.write(f"{len(q)}\n{','.join(map(str, q))},\nignored\n{','.join(map(str, r))},\n")
            keys.write(f"{sid}\n")
    return path, ids


def test_ability_weighted_attempts_and_fallbacks():
    # Two students answer q1 50 times in total, with weights 0.75 and 0.5.
    # A third has zero proficiency; q3 has too few responses despite high accuracy.
    students = [
        np.array([[1, 1]] * 30 + [[2, 0]] * 10),
        np.array([[1, 0]] * 20 + [[3, 1]] * 20),
        np.array([[4, 0]] * 50),
    ]
    beta = estimate_difficulty(students, num_questions=5)
    assert beta.dtype == np.float32
    np.testing.assert_allclose(beta, [0.5, 1 - 22.5 / 32.5, 0.5, 0.5, 0.5, 0.5])
    beta = estimate_difficulty(students, num_questions=5, min_responses=10)
    assert beta[2] == 1 and beta[3] == 0


@pytest.mark.parametrize("id_base", [0, 1])
@pytest.mark.parametrize("declared_length", [2, 3])
def test_raw_id_boundaries_and_padding(tmp_path, id_base, declared_length):
    path, _ = write_history_file(tmp_path, "sample", [
        ("a", [id_base, id_base + 2, -1], [1, 0, -1]),
    ])
    _, lines = path.read_text().split("\n", 1)
    path.write_text(f"{declared_length}\n{lines}")
    with pytest.warns(UserWarning, match="cannot be verified"):
        histories = read_histories(path, 3, id_base)
    data = make_subsequences(histories.values(), 3, 3)
    np.testing.assert_array_equal(data, [[[1, 1, 2], [3, 6, 1], [0, 0, 0]]])


@pytest.mark.parametrize("q,r", [
    ([1, 0], [0, 1]), ([1, 4], [1, 0]), ([1, 2], [1, 2]),
    ([1, 2], [1, -1]), ([1, -1, 2], [1, -1, 0]), ([-1], [-1]),
])
def test_reject_invalid_ids_answers_and_padding(tmp_path, q, r):
    path, ids = write_history_file(tmp_path, "bad", [("a", q, r)])
    with pytest.raises(ValueError):
        read_histories(path, 3, 1, ids)


def test_split_groups_students_before_chunking_and_fits_train_only(tmp_path):
    # Each student has one unique question and two fragments interleaved in the file.
    records = [(q, [q, q, q], [1, 1, 1]) for q in range(1, 51)]
    path, ids = write_history_file(tmp_path, "pool", records * 2)
    train, valid, test, beta = getDataLoader(
        4, 50, 3, train_path=path, train_ids_path=ids, id_base=1, min_responses=6,
    )
    sets = [set(loader.dataset[..., 0].unique().tolist()) for loader in (train, valid, test)]
    assert list(map(len, sets)) == [36, 4, 10]
    assert set.union(*sets) == set(range(1, 51))
    assert [len(loader.dataset) for loader in (train, valid, test)] == [72, 8, 20]
    assert torch.all(beta[list(sets[0])] == 0)
    assert torch.all(beta[list(sets[1] | sets[2] | {0})] == 0.5)


def test_sidecars_merge_before_proficiency_and_detect_student_overlap(tmp_path):
    path, ids = write_history_file(tmp_path, "pool", [
        ("one", [1, 1], [1, 1]), ("two", [1, 2], [0, 1]), ("one", [2, 2], [0, 0]),
    ])
    histories = read_histories(path, 2, 1, ids)
    assert histories["one"].tolist() == [[1, 1], [1, 1], [2, 0], [2, 0]]
    np.testing.assert_allclose(estimate_difficulty(histories.values(), 2, 1), [0.5, 1/3, 2/3])
    test_path, test_ids = write_history_file(tmp_path, "test", [("two", [1, 2], [1, 1])])
    options = dict(train_path=path, train_ids_path=ids, id_base=1,
                   test_path=test_path, test_ids_path=test_ids, min_responses=1)
    with pytest.raises(ValueError, match="share student IDs"):
        getDataLoader(4, 2, 3, **options)
    test_ids.write_text("three\n", encoding="utf-8")
    train, valid, test, beta = getDataLoader(4, 2, 3, **options)
    test_path.write_text("2\n1,2\n0,0\n0,0\n", encoding="utf-8")
    train2, valid2, test2, beta2 = getDataLoader(4, 2, 3, **options)
    assert torch.equal(train.dataset, train2.dataset)
    assert torch.equal(valid.dataset, valid2.dataset)
    assert not torch.equal(test.dataset, test2.dataset)
    assert torch.equal(beta, beta2)


@pytest.mark.parametrize("sidecar", ["a\n", "a\n\n", "a\nb\nc\n"])
def test_sidecar_must_have_one_id_per_history(tmp_path, sidecar):
    path, ids = write_history_file(tmp_path, "sample", [("a", [1, 2], [0, 1])] * 2)
    ids.write_text(sidecar, encoding="utf-8")
    with pytest.raises(ValueError, match="student ID"):
        read_histories(path, 2, 1, ids)


def test_offline_export_groups_fragments_like_training(tmp_path, monkeypatch):
    import json
    import sys
    from KnowledgeTracing.data.difficulty import export_difficulty

    pool, _ = write_history_file(tmp_path, "train", [
        ("same", [1] * 25, [1] * 25), ("same", [1] * 25, [0] * 25),
        ("other", [1] * 50, [1] * 50),
    ])
    out = tmp_path / "difficulty.json"
    monkeypatch.setattr(sys, "argv", ["export", "--train-only", str(pool), "--output", str(out)])
    export_difficulty(num_questions=1, id_base=1)
    # Weights are 0.5 and 1.0. Counting fragments as students would produce 0.
    assert json.loads(out.read_text())["1"] == pytest.approx(1 - 62.5 / 75)
