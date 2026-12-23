"""Convert chronological, non-overlapping question-level XES records to KT blocks."""

import argparse
import csv
from pathlib import Path


def process_knowledge_tracing_csv(file_path, output_path):
    """Keep one response per attempt, even if an exercise has multiple concepts."""
    output_path = Path(output_path)
    ids_path = output_path.with_suffix(".ids")
    if output_path.exists() or ids_path.exists() or output_path == ids_path:
        raise FileExistsError("Choose new, distinct paths for the KT data and student IDs")
    with open(file_path, newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if not {"uid", "questions", "concepts", "responses"}.issubset(reader.fieldnames or ()):
            raise ValueError("Expected uid, questions, concepts and responses columns")
        with output_path.open("x", encoding="utf-8") as out, ids_path.open("x", encoding="utf-8") as ids:
            for i, row in enumerate(reader, 1):
                uid = row["uid"].strip()
                columns = [row[key].strip().strip(",") for key in ("questions", "concepts", "responses")]
                sizes = [len(seq.split(",")) for seq in columns]
                if not uid or len(uid.splitlines()) != 1 or len(set(sizes)) != 1:
                    raise ValueError(f"Invalid question-level record {i}")
                # Keep the source UID so fragments are grouped before splitting.
                ids.write(uid + "\n")
                out.write("\n".join([str(sizes[0]), *columns]) + "\n")
    return output_path, ids_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Question-level CSV with the original uid column")
    parser.add_argument("output", help="New four-line CSV. Also writes an adjacent .ids file")
    args = parser.parse_args()
    process_knowledge_tracing_csv(args.input, args.output)
