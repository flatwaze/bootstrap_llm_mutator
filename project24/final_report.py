"""Сравнение Mean и Bootstrap на одном сиде."""

import csv
from collections import defaultdict
from decimal import Decimal

from .backends import INITIAL_PROMPT


def show_champions(pair):
    for rule, run in pair["runs"].items():
        print(f"\n{rule} · точность на C {run['finalist_accuracy']:.1%}")
        print(run["champion"])


def show_errors(pair, limit=2):
    # Сопоставляем решения по ID, чтобы показывать одну задачу и оба ответа рядом.
    errors = {}
    for rule, run in pair["runs"].items():
        errors[rule] = {row["id"]: row for row in run["holdout"] if not row["exact"]}

    common = [key for key in errors["mean"] if key in errors["bootstrap"]]
    print(f"Общих ошибок на C — {len(common)}")
    if common:
        for key in common[:limit]:
            task = errors["mean"][key]
            print(f"\n{key} · {task['question']}\nЭталон — {task['expected']}")
            for rule, rows in errors.items():
                print(f"{rule} — {rows[key]['answer']}")
    else:
        for rule, rows in errors.items():
            print(f"{rule} · ошибок {len(rows)}")
            for task in list(rows.values())[:limit]:
                print(task["question"], "Эталон —", task["expected"], "Ответ —", task["answer"], sep="\n")


def show_costs(directory, pair):
    # Складываем стоимость отдельных запросов, включая оплаченные повторы после сбоев.
    costs = defaultdict(Decimal)
    with (directory / "journal.csv").open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["cost_usd"]:
                costs[row["phase"], row["rule"]] += Decimal(row["cost_usd"])

    start = costs["baseline", ""] + costs["mistakes", ""]
    print(f"Общий старт на A и B ${start:.6f} · тест стартовой инструкции ${costs['holdout', 'baseline']:.6f}")
    # Одинаковые инструкции проверяли один раз. Для отдельного запуска нужна полная цена теста.
    tests = {INITIAL_PROMPT: costs["holdout", "baseline"]}
    with (directory / "costs.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "shared_start_usd", "mutations_usd", "search_with_start_usd", "test_usd"])
        for rule, run in pair["runs"].items():
            mutations = costs["search", rule]
            test = tests.setdefault(run["champion"], costs["holdout", rule])
            writer.writerow([rule, start, mutations, start + mutations, test])
            print(f"{rule} · поиск со стартом ${start + mutations:.6f} · тест ${test:.6f}")
    print(f"Фактически списано за всю серию с учётом общих запросов ${sum(costs.values()):.6f}")
