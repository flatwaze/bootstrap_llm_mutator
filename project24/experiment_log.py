"""Журнал эксперимента и короткие сообщения о ходе прогона."""

import csv
from threading import Lock
from statistics import mean
import json
from typing import TextIO

CSV_FIELDS = (
    "event", "phase", "temperature", "seed", "rule", "attempt", "role", "task_id",
    "accepted", "neutral_move", "fixed", "broken", "mean_difference", "bootstrap_lower", "error", "cost_usd", "total_usd",
)


def trial_record(state, decision) -> dict:
    # На рабочем графе баллы лежат по ID. В отчёте сохраняем два вектора в одном порядке.
    champion_scores = state["champion_scores"]
    candidate_scores = state["candidate_scores"]
    return {
        "attempt": len(state["history"]) + 1,
        "champion": state["champion"],
        "champion_scores": [{"id": task_id, "exact": champion_scores[task_id]}
                            for task_id in candidate_scores],
        "feedback": state["feedback"],
        "candidate": state["candidate"],
        "candidate_scores": [{"id": task_id, "exact": score}
                             for task_id, score in candidate_scores.items()],
        **decision,
    }


class ExperimentLog:
    def __init__(self, events: TextIO, journal: TextIO) -> None:
        self.lock = Lock()
        self.events = events
        self.journal = journal
        self.csv = csv.DictWriter(journal, fieldnames=CSV_FIELDS)
        self.csv.writeheader()
        self.total_usd = "0"
        self.attempts = 0

    def write(self, event: dict) -> None:
        with self.lock:
            self._write(event)

    def _write(self, event: dict) -> None:
        self.events.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        self.events.flush()

        context = event.get("context", {})
        trial = event.get("trial", {})
        phase = event.get("phase", context.get("phase"))
        kind = event.get("event", "api" if "role" in event else phase)
        if kind == "usage":
            self.total_usd = event["cost_usd"]
        else:
            self.total_usd = event.get("total_usd", self.total_usd)
        row = {
            "event": kind,
            "phase": phase,
            "temperature": event.get("temperature", context.get("solver_temperature")),
            "seed": event.get("seed", context.get("pair_seed")),
            "rule": event.get("rule", context.get("rule")),
            "attempt": trial.get("attempt"),
            "role": event.get("role"),
            "task_id": event.get("task_id"),
            "accepted": trial.get("accepted"),
            "neutral_move": trial.get("neutral_move"),
            "fixed": trial.get("fixed"),
            "broken": trial.get("broken"),
            "mean_difference": trial.get("mean_difference"),
            "bootstrap_lower": trial.get("bootstrap_lower"),
            "error": event.get("error"),
            "cost_usd": event.get("cost_usd") if kind == "api" else None,
            "total_usd": self.total_usd,
        }
        self.csv.writerow(row)
        self.journal.flush()
        self.show(row, event)

    def show(self, row, event):
        kind = row["event"]
        if kind == "config":
            settings = event["settings"]
            self.attempts = settings["attempts"]
            mode = f"{settings['model']} через OpenRouter, лимит прогона ${settings['budget']}"
            print(f"[старт] {mode}", flush=True)
        elif kind == "trial":
            trial = event["trial"]
            status = "принят" if trial["accepted"] else "отклонён"
            if trial["neutral_move"]:
                status = "принят при ничьей"
            scores = trial["candidate_scores"]
            score = f"{mean(item['exact'] for item in scores):.1%}" if scores else "нет оценок"
            print(f"Метод {row['rule']} · шаг мутации {row['attempt']}/{self.attempts} · "
                  f"точность кандидата на B {score} · {status}", flush=True)
        elif kind == "api" and row["error"]:
            print(f"Ошибка API · {row['role']} · {row['error']}", flush=True)
        elif kind == "evaluated":
            print(f"Сид {row['seed']} · точность на тесте C · старт {event['baseline']:.1%}", flush=True)
            for rule, score in event["accuracies"].items():
                print(f"Метод {rule} · результат на тесте {score:.1%}", flush=True)
        elif kind == "usage":
            print(f"Расход ${float(self.total_usd):.4f} · запросов {sum(event['calls'].values())}", flush=True)
