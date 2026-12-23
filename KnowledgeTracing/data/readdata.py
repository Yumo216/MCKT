"""KT histories. Split whole students, then construct right-padded subsequences."""

import warnings
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

import numpy as np


def id_file(data_path, explicit):
    """The XES converter saves e.g. train.ids alongside train.csv."""
    candidate = Path(data_path).with_suffix(".ids")
    return explicit or (candidate if candidate.is_file() else None)


def read_histories(path, num_questions, id_base, ids_path=None):
    """Read (length, questions, skills, responses) blocks in chronological order.

    An optional sidecar has one student ID per block. Multiple blocks with the
    same ID must be ordered, non-overlapping parts of that student's history.
    """
    if id_base not in (0, 1) or num_questions < 1:
        raise ValueError("Expected id_base 0 or 1 and a positive question count")
    if ids_path is None:
        warnings.warn(
            f"{path}: assuming one student per four-line block. "
            "Student isolation cannot be verified without ID sidecars.",
            stacklevel=2,
        )
        ids = None
    else:
        ids = Path(ids_path).read_text(encoding="utf-8-sig").splitlines()
        if any(not sid.strip() for sid in ids):
            raise ValueError(f"{ids_path}: empty student ID")

    groups = defaultdict(list)
    blocks = 0
    with open(path, encoding="utf-8-sig") as source:
        for blocks, (length, questions, _, answers) in enumerate(zip_longest(*[source] * 4), 1):
            if answers is None:
                raise ValueError(f"{path}: incomplete four-line block {blocks}")
            if ids is not None and blocks > len(ids):
                raise ValueError(f"{ids_path}: too few student IDs")
            student = blocks if ids is None else ids[blocks - 1].strip()
            n = int(length.strip().strip(","))
            q = np.array(questions.strip().strip(",").split(","), dtype=np.int64)
            r = np.array(answers.strip().strip(",").split(","), dtype=np.int64)
            # Some sources retain right padding as pairs of -1. Never interpret
            # a raw 0 as padding: it is the first valid exercise for XES3G5M.
            n_valid = np.count_nonzero(r != -1)
            if len(q) != len(r) or n not in (n_valid, len(r)):
                raise ValueError(f"{path}: inconsistent length at block {blocks}")
            if not n_valid or np.any(q[n_valid:] != -1) or np.any(r[n_valid:] != -1):
                raise ValueError(f"{path}: invalid padding at block {blocks}")
            q = q[:n_valid] + (1 - id_base)
            r = r[:n_valid]
            if q.min() < 1 or q.max() > num_questions:
                raise ValueError(f"{path}: question ID out of range at block {blocks}")
            if r.min() < 0 or r.max() > 1:
                raise ValueError(f"{path}: nonbinary answer at block {blocks}")
            groups[student].append(np.column_stack((q, r)))

    if not groups:
        raise ValueError(f"{path}: no histories")
    if ids is not None and len(ids) != blocks:
        raise ValueError(f"{ids_path}: too many student IDs")
    return {sid: np.concatenate(parts) if len(parts) > 1 else parts[0]
            for sid, parts in groups.items()}


def split_students(students, holdout_fraction, seed):
    """Split before chunking, with a seed independent of model initialization."""
    count = int(np.ceil(len(students) * holdout_fraction))
    if not 0 < count < len(students):
        raise ValueError("Too few students to form nonempty partitions")
    order = np.random.default_rng(seed).permutation(len(students))
    return [students[i] for i in order[count:]], [students[i] for i in order[:count]]


def make_subsequences(students, max_step, num_questions):
    """Return [sequence, time, (q, qa, r+1)], reserving zero for padding."""
    if max_step < 2:
        raise ValueError("max_step must allow at least one next-question target")
    # A singleton has no next-question target. It still contributes to beta.
    chunks = [h[start:start + max_step] for h in students
              for start in range(0, len(h) - 1, max_step)]
    if not chunks:
        raise ValueError("Partition has no valid next-question targets")
    data = np.zeros((len(chunks), max_step, 3), dtype=np.int64)
    for i, chunk in enumerate(chunks):
        q, r = chunk.T
        data[i, :len(q), 0] = q
        data[i, :len(q), 1] = q + (1 - r) * num_questions
        data[i, :len(q), 2] = r + 1
    return data
