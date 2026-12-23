"""Student-proficiency-weighted difficulty (dissertation section 4.1.3)."""

import numpy as np


def estimate_difficulty(training_students, num_questions, min_responses=50):
    """Return beta for internal IDs 1..Q, including repeated attempts."""
    if min_responses < 1:
        raise ValueError("min_responses must be positive")
    attempts = np.zeros(num_questions + 1, dtype=np.int64)
    weights = np.zeros(num_questions + 1, dtype=np.float64)
    correct = np.zeros_like(weights)
    for history in training_students:
        q, r = history.T
        proficiency = r.mean()
        # Repeated indices contribute once per response, including retries.
        np.add.at(attempts, q, 1)
        np.add.at(weights, q, proficiency)
        np.add.at(correct, q, proficiency * r)

    reliable = (attempts >= min_responses) & (weights > 0)
    beta = np.full(num_questions + 1, 0.5, dtype=np.float32)
    beta[reliable] = 1.0 - correct[reliable] / weights[reliable]
    return beta


def export_difficulty(num_questions, id_base):
    """Optional offline export for a pre-split training partition only."""
    import argparse
    import json
    from KnowledgeTracing.data.readdata import id_file, read_histories

    parser = argparse.ArgumentParser(description=export_difficulty.__doc__)
    parser.add_argument("--train-only", required=True, help="Excludes validation and test students")
    parser.add_argument("--ids", help="One student ID per four-line block")
    parser.add_argument("--output", required=True, help="New JSON file keyed by original exercise ID")
    args = parser.parse_args()
    students = read_histories(args.train_only, num_questions, id_base,
                              id_file(args.train_only, args.ids))
    beta = estimate_difficulty(students.values(), num_questions)
    with open(args.output, "x", encoding="utf-8") as out:
        json.dump(dict(enumerate(beta[1:].tolist(), start=id_base)), out)
