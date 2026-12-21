"""Запуск эксперимента №24. Платные запросы выполняются только с --live."""

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from project24.backends import INITIAL_PROMPT, SOLVER_MODEL, ROLE_INSTRUCTIONS, OpenRouter
from project24.data import DEFAULT_SPLIT_SIZES, data_read, download_gsm8k, split
from project24.evaluation import accuracy
from project24.experiment import evaluate_pair, search_pair
from project24.experiment_log import ExperimentLog

ROOT = Path(__file__).resolve().parent
SEEDS = range(24, 34)


def write_csv(pairs, output):
    """Записывает строку на каждое правило в каждом переданном повторе."""
    rows = []
    for pair in pairs:
        for rule, run in pair["runs"].items():
            finalist_accuracy = run.get("finalist_accuracy")
            if finalist_accuracy is None:
                # В старых отчётах ответы финалиста лежали внутри holdout.
                finalist_accuracy = accuracy(run["holdout"]["finalist"])
            rows.append({
                "temperature": pair["temperature"], "seed": pair["seed"],
                "rule": rule,
                "accept_ties": pair.get("accept_ties", False),
                "neutral_moves": sum(t.get("neutral_move", False) for t in run.get("history", [])),
                "accepted": sum(bool(t["accepted"]) for t in run.get("history", [])),
                "baseline_accuracy": pair.get("baseline_accuracy"),
                "work_accuracy": run.get("work_accuracy"),
                "finalist_accuracy": finalist_accuracy,
                "gain": run.get("gain"),
                "winner_curse": run.get("winner_curse"),
            })
    if rows:
        with output.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def run(args, seeds=SEEDS, *, client=None):
    """Запускает оба правила и сохраняет отдельный CSV для каждого сида."""
    if not args.budget.is_finite() or args.budget <= 0:
        raise ValueError("Use a positive finite USD budget.")
    if client is None and not args.live:
        raise ValueError("Для запуска через OpenRouter укажите --live или передайте client.")
    seeds = list(seeds)
    train, test, sources = data_read(args.data_dir or ROOT / "data")
    sizes = {name: getattr(args, f"{name}_size") for name in DEFAULT_SPLIT_SIZES}

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    directory = args.output_dir / stamp
    directory.mkdir(parents=True)
    print(f"Результаты в {directory}", flush=True)

    with (
        (directory / "events.jsonl").open("x", encoding="utf-8") as events,
        (directory / "journal.csv").open("x", encoding="utf-8", newline="") as journal,
    ):
        log = ExperimentLog(events, journal).write
        if client is None:
            client = OpenRouter(args.model, args.provider, args.budget)
        client.log = log
        temperatures = client.temperatures
        temperature = temperatures["solver"]
        report = {
            "mode": "live",
            "settings": {
                "seeds": seeds,
                "solver_temperature": temperature,
                "max_tokens": client.max_tokens,
                "attempts": args.attempts,
                "bootstrap_draws": args.bootstrap_draws,
                "alpha": args.alpha,
                "mutator_examples": args.mutator_examples,
                "accept_ties": args.accept_ties, "repeats": args.repeats,
                "split_sizes": sizes,
                "model": client.models["solver"],
                "critic_model": client.models["critic"],
                "critic_temperature": temperatures["critic"],
                "mutator_model": client.models["mutator"],
                "mutator_temperature": temperatures["mutator"],
                "provider": client.provider,
                "budget": client.budget,
            },
            "initial_prompt": INITIAL_PROMPT,
            "role_instructions": ROLE_INSTRUCTIONS,
            "sources": sources,
            "pairs": [],
        }
        log({"phase": "config", **report})
        try:
            for seed in seeds:
                # Оба метода получают одинаковые задачи. Набор C используем только в конце.
                splits = split(train, test, seed, sizes)
                print(f"\nСид {seed} · решаем задачи со стартовой инструкцией", flush=True)
                runs = search_pair(
                    client.bind, splits["mutation"], splits["work"], temperature, seed,
                    args.attempts, args.bootstrap_draws, log, mutator_examples=args.mutator_examples,
                    accept_ties=args.accept_ties, repeats=args.repeats, alpha=args.alpha,
                )
                pair = {
                    "seed": seed, "temperature": temperature, "runs": runs,
                    "accept_ties": args.accept_ties, "repeats": args.repeats,
                    "splits": {name: [task["id"] for task in tasks] for name, tasks in splits.items()},
                }
                # Открываем holdout после завершения обоих поисков для этого сида.
                print("Проверяем стартовую инструкцию и финалистов на C", flush=True)
                evaluate_pair(client.bind, pair, splits["holdout"])
                write_csv([pair], directory / f"seed_{seed}.csv")
                report["pairs"].append(pair)
                write_csv(report["pairs"], directory / "summary.csv")
                report["usage"] = client.usage()
                (directory / "report.json").write_text(
                    json.dumps(report, ensure_ascii=False, default=str), encoding="utf-8",
                )
                log({"phase": "evaluated", "temperature": temperature, "seed": seed,
                     "baseline": pair["baseline_accuracy"],
                     "accuracies": {rule: state["finalist_accuracy"] for rule, state in runs.items()}})
        finally:
            report["usage"] = client.usage()
            log({"phase": "usage", **report["usage"]})

            (directory / "report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8",
            )
    return directory


def show_results(directory):
    """Печатаем среднюю точность на свежих задачах по всем сидам."""
    from statistics import mean

    with (directory / "summary.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    print(f"Стартовая инструкция · {mean(float(r['baseline_accuracy']) for r in rows):.1%}")
    for rule in ("mean", "bootstrap"):
        group = [r for r in rows if r["rule"] == rule]
        score = mean(float(r["finalist_accuracy"]) for r in group)
        gain = mean(float(r["gain"]) for r in group)
        print(f"Метод {rule} · точность на тесте {score:.1%} · прирост {100 * gain:+.1f} п.п.")


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--download-gsm8k", action="store_true")
    parser.add_argument("--summarize", type=Path, help="Rebuild summary.csv from a report.json.")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--model", default=SOLVER_MODEL)
    parser.add_argument("--provider", default="mistral")
    parser.add_argument("--runs", type=int, default=len(SEEDS), help="Number of consecutive seeds.")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--accept-ties", action="store_true")
    parser.add_argument("--mutator-examples", type=int, default=3)
    parser.add_argument("--seed", type=int, default=SEEDS.start, help="First seed.")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--bootstrap-draws", type=int, default=4000)
    parser.add_argument("--budget", type=Decimal, default=Decimal("1"))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    for name, size in DEFAULT_SPLIT_SIZES.items():
        parser.add_argument(f"--{name}-size", type=int, default=size)
    return parser


def main():
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    parser = make_parser()
    args = parser.parse_args()
    try:
        if args.summarize:
            report = json.loads(args.summarize.read_text(encoding="utf-8"))
            write_csv(report.get("pairs", []), args.summarize.with_name("summary.csv"))
            return
        if args.download_gsm8k:
            download_gsm8k(args.data_dir or ROOT / "data")
            return
        run(args, range(args.seed, args.seed + args.runs))
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "\nПрогон остановлен. Уже записанные события есть в журнале.\n")


if __name__ == "__main__":
    main()
