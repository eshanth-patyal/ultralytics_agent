from __future__ import annotations

import json
from pathlib import Path

from eval.config import SOURCES


def load_questions(path: Path, limit: int | None) -> list[dict]:
    questions = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                questions.append(json.loads(line))
    if limit is not None:
        return questions[:limit]
    return questions


def question_sources(question: dict) -> list[str]:
    names = []
    for source_type in question.get("expected_source_type") or []:
        if source_type not in SOURCES:
            raise ValueError(f"{question['id']} has unknown source type {source_type}")
        if source_type not in names:
            names.append(source_type)
    if not names:
        raise ValueError(f"{question['id']} has no expected source")
    return names


def gold_files(question: dict) -> list[str]:
    files = []
    for reference in question.get("expected_references") or []:
        path = reference.get("file")
        if path and path not in files:
            files.append(path)
    return files