"""Load coin waiting-time datasets in their recorded order."""

import json
from pathlib import Path


def expected_tosses(pattern: str) -> int:
    if not isinstance(pattern, str) or not pattern or set(pattern) - {"H", "T"}:
        raise ValueError(f"Invalid coin pattern: {pattern!r}")
    return sum(2**k for k in range(1, len(pattern) + 1) if pattern[:k] == pattern[-k:])


def load_dataset(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Expected a nonempty list in {path}")
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or row.keys() != {"pattern", "answer"}:
            raise ValueError(f"Invalid dataset row in {path}: {row!r}")
        pattern, answer = row["pattern"], row["answer"]
        expected = expected_tosses(pattern)
        if type(answer) is not int or answer != expected or pattern in seen:
            raise ValueError(f"Incorrect answer or duplicate pattern in {path}: {pattern}")
        seen.add(pattern)
    return rows


def load_datasets(train_path, test_path):
    train, test = load_dataset(train_path), load_dataset(test_path)
    if {row["pattern"] for row in train} & {row["pattern"] for row in test}:
        raise ValueError("Training and test datasets overlap")
    return train, test
