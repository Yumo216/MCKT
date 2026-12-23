"""Optional training-only export. The training entry point computes beta in memory."""

if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from KnowledgeTracing.Constant.Constants import question
    from KnowledgeTracing.data.difficulty import export_difficulty

    export_difficulty(question["ASSIST17"], id_base=1)
