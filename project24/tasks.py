"""Формат задачи и числового ответа."""

from typing import TypedDict


NUMBER = r"[+-]?(?:[0-9]+/[0-9]+|[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"


class Task(TypedDict):
    id: str
    question: str
    solution: str
    expected: int | str
