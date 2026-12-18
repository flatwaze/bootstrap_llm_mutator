"""Решатель и проверка числового ответа по эталону."""

import re
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

from .model_calls import Ask, ask_solver
from .tasks import NUMBER, Task


def parse_final(answer: str) -> str | None:
    # Принимаем Final, FINAL и Final Answer с оформлением Markdown.
    lines = [line.strip().lstrip("#").strip() for line in answer.strip().splitlines()]
    label = r"(?i)(?:\*\*)?final(?: answer)?\s*:(?:\*\*)?\s*"
    finals = [i for i, line in enumerate(lines) if re.match(label, line)]
    if not finals:
        return None

    # После заголовка допускается только числовой ответ, в том числе на следующей строке.
    values = []
    for i in finals:
        tail = re.sub(label, "", lines[i])
        if not tail and i + 1 < len(lines):
            i += 1
            tail = lines[i]
        # Точка в конце фразы не меняет число. Она бывает и внутри **250.**, и после **250**.
        punctuation = ".,;:!?… "
        value = tail.rstrip(punctuation).removeprefix("**").removesuffix("**")
        value = value.strip().rstrip(punctuation)
        if re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?", value):
            value = value.replace(",", "")
        if re.fullmatch(NUMBER, value):
            values.append(value)
        elif i == len(lines) - 1:
            return None

    if i != len(lines) - 1 or len(set(values)) != 1:
        return None
    try:
        Fraction(values[-1])
    except (ValueError, ZeroDivisionError):
        return None
    return values[-1]


def final_number(answer: str) -> Fraction | None:
    text = parse_final(answer)

    return Fraction(text) if text is not None else None


def final_integer(answer: str) -> int | None:
    number = final_number(answer)

    return int(number) if number is not None and number.denominator == 1 else None


def accuracy(scores):
    """Доля правильных ответов."""
    correct = sum(row["exact"] for row in scores)
    return correct / len(scores)


def check_answer(answer: str, task: Task) -> int:
    # Сравниваем числа, поэтому 1/2 и 0.5 равны. Если FINAL нет, ставим 0.
    return int(final_number(answer) == Fraction(task["expected"]))


def solve_task(ask, prompt, task, repeats):
    # Считаем долю верных ответов. Для разбора сохраняем один ошибочный ответ, если он был.
    correct = 0
    row = dict(task)
    for repeat in range(repeats):
        answer, reason = ask_solver(ask, prompt, task["id"], task["question"], repeat)
        if check_answer(answer, task):
            correct += 1
            row.setdefault("answer", answer)
        else:
            row["answer"] = answer
            row["error"] = "wrong_number"
            if final_number(answer) is None:
                row["error"] = "token_limit" if reason == "length" else "invalid_final"
                if row["error"] == "invalid_final":
                    row["invalid_output"] = answer
                    row["format_errors"] = row.get("format_errors", 0) + 1

    row["exact"] = correct / repeats
    return row


def solve_tasks(ask, prompt, tasks, repeats=1):
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = [pool.submit(solve_task, ask, prompt, task, repeats) for task in tasks]
        yield from zip(tasks, results)


def grade(ask, prompt, tasks, repeats=1):
    return [result.result() for _, result in solve_tasks(ask, prompt, tasks, repeats)]


def sample_examples(scores, rng, limit=3):
    """На каждую попытку выбираем до трёх ошибок и одно верное решение из A."""
    mistakes = [row for row in scores if row["exact"] < 0.5]
    correct = [row for row in scores if row["exact"] == 1]

    # Сохраняем пример неверного формата, даже если следующий ответ был правильным.
    selected = []
    bad_format = [row for row in scores if row.get("format_errors")]
    if bad_format and limit:
        row = rng.choice(bad_format)
        example = dict(row, error="invalid_final")
        example["answer"] = example.pop("invalid_output")
        selected.append(example)
        mistakes = [item for item in mistakes if item["id"] != row["id"]]

    cut_short = [row for row in mistakes if row.get("error") == "token_limit"]
    if cut_short and len(selected) < limit:
        row = rng.choice(cut_short)
        selected.append(row)
        mistakes.remove(row)

    selected += rng.sample(mistakes, min(limit - len(selected), len(mistakes)))
    success = rng.choice(correct) if correct else None
    return selected, success
