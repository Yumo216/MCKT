"""Assemble loaders and a frozen difficulty table fitted on training students."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from KnowledgeTracing.data.difficulty import estimate_difficulty
from KnowledgeTracing.data.readdata import id_file, make_subsequences, read_histories, split_students


def getDataLoader(batch_size, num_of_questions, max_step, *, train_path,
                  id_base, test_path=None, train_ids_path=None, test_ids_path=None,
                  seed=3, min_responses=50):
    """Use a pre-split test file or hold out 20% of students from a full input.

    The remaining student pool is divided 90/10 for training and validation.
    The split seed is independent of model initialization and batch shuffling.
    """
    train_ids_path = id_file(train_path, train_ids_path)
    pool = read_histories(train_path, num_of_questions, id_base, train_ids_path)
    if test_path is None:
        if test_ids_path is not None:
            raise ValueError("test_ids_path requires test_path")
        remaining, test = split_students(list(pool.values()), 0.2, seed)
    else:
        if Path(train_path).samefile(test_path):
            raise ValueError("Training and test paths refer to the same file")
        test_ids_path = id_file(test_path, test_ids_path)
        held_out = read_histories(test_path, num_of_questions, id_base, test_ids_path)
        if train_ids_path and test_ids_path and not pool.keys().isdisjoint(held_out):
            raise ValueError("Training pool and test file share student IDs")
        remaining = list(pool.values())
        test = list(held_out.values())
    train, validation = split_students(remaining, 0.1, seed)
    difficulty = torch.from_numpy(estimate_difficulty(train, num_of_questions, min_responses))

    def loader(students, shuffle=False):
        data = make_subsequences(students, max_step, num_of_questions)
        return DataLoader(torch.from_numpy(data), batch_size=batch_size, shuffle=shuffle)

    return loader(train, shuffle=True), loader(validation), loader(test), difficulty


def getDatasetPaths(dataset):
    root = Path(__file__).resolve().parents[2] / "KTDataset"
    if dataset == "ASSIST17":
        folder = root / "assist2017"
        return folder / "assist2017_pid_train.csv", folder / "assist2017_pid_test.csv"
    if dataset == "XES3G5M":
        folder = root / "XES3G5M"
        return folder / "original_train.csv", folder / "original_test.csv"
    raise ValueError(f"Dataset {dataset} is not recognized.")
