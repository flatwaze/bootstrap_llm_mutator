"""Чтение и воспроизводимое разбиение GSM8K."""

import hashlib
import json
import random
import re
from fractions import Fraction
from pathlib import Path
from urllib.request import urlopen

from .tasks import NUMBER, Task

GSM8K_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/"
DEFAULT_SPLIT_SIZES = {"mutation": 30, "work": 40, "holdout": 100}


def _read_file(file: Path, seen: set[str]) -> tuple[list[Task], dict]:
    raw = file.read_bytes()
    tasks = []
    unsupported = []
    for line_no, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        row = json.loads(line)
        question = row["question"].strip()
        solution, marker, answer = row["answer"].rpartition("####")
        if not question or not marker:
            raise ValueError(f"{file.name}:{line_no}: missing question or GSM8K answer marker.")
        number = answer.strip().replace(",", "")
        if not re.fullmatch(NUMBER, number):
            unsupported.append(line_no)
            continue
        try:
            expected = str(Fraction(number))
        except (ValueError, ZeroDivisionError):
            unsupported.append(line_no)
            continue
        key = " ".join(question.split()).casefold()
        if key in seen:
            continue
        seen.add(key)
        # В GSM8K до #### идут шаги решения, после — числовой ответ.
        tasks.append({
            "id": f"{file.stem}-{line_no}", "question": question,
            "solution": solution.strip(), "expected": expected,
        })

    return tasks, {"sha256": hashlib.sha256(raw).hexdigest(),
                   "unsupported_reference_lines": unsupported}


def data_read(directory: Path):
    """Читает train и test, исключая задачи с одинаковыми условиями."""
    seen = set()
    train, train_source = _read_file(directory / "train.jsonl", seen)
    test, test_source = _read_file(directory / "test.jsonl", seen)
    return train, test, {"train": train_source, "test": test_source}


def split(train: list[Task], test: list[Task], seed: int, sizes: dict[str, int]) -> dict:
    """Делит train на A и B, а из test берёт задачи для финальной проверки."""
    train, test = train.copy(), test.copy()
    random.Random(f"{seed}:train").shuffle(train)
    random.Random(f"{seed}:test").shuffle(test)
    mutation, work = sizes["mutation"], sizes["work"]
    holdout = sizes["holdout"]
    if min(mutation, work, holdout) < 1:
        raise ValueError("Each split needs at least one task.")
    if len(train) < mutation + work or len(test) < holdout:
        raise ValueError("GSM8K does not have enough unique tasks for the requested split sizes.")
    return {
        "mutation": tuple(train[:mutation]),
        "work": tuple(train[mutation:mutation + work]),
        "holdout": tuple(test[:holdout]),
    }


def load_splits(directory: Path, seed: int, sizes: dict[str, int]) -> tuple[dict, dict]:
    """Готовит три набора для запуска и сохраняет сведения об исходных файлах."""
    train, test, sources = data_read(directory)
    return split(train, test, seed, sizes), sources


def download_gsm8k(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("train.jsonl", "test.jsonl"):
        target = directory / name
        if not target.exists():
            with urlopen(GSM8K_URL + name, timeout=30) as response:
                raw = response.read()
            with target.open("xb") as file:
                file.write(raw)
