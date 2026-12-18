"""Запуск двух правил отбора и проверка итоговых чемпионов."""

from statistics import mean

from .backends import INITIAL_PROMPT
from .evaluation import accuracy, grade
from .gates import RULES
from .graph import SearchGraph


def search_pair(bind, mutation_tasks, work, temperature, seed, attempts, draws, log, *,
                mutator_examples=3, repeats=1, accept_ties=False, alpha=0.05):
    """Запускает два поиска с одной стартовой инструкцией и общими стартовыми баллами.

    Возвращает чемпиона, его баллы и историю попыток для каждого правила.
    """
    # Оба правила получают одни и те же баллы стартового промпта на B.
    baseline_ask = bind(temperature, seed, "baseline")
    baseline = grade(baseline_ask, INITIAL_PROMPT, work, repeats)
    baseline_scores = {row["id"]: row["exact"] for row in baseline}

    # Один раз сохраняем решения стартового промпта на A для обоих правил.
    ask_a = bind(temperature, seed, "mistakes")
    solutions = grade(ask_a, INITIAL_PROMPT, mutation_tasks, repeats)
    start = {
        "champion": INITIAL_PROMPT, "champion_scores": baseline_scores,
        "solutions": solutions, "history": [],
    }

    runs = {}
    for rule in RULES:
        graph = SearchGraph(
            bind(temperature, seed, "search", rule), mutation_tasks, work, rule=rule,
            attempts=attempts, seed=seed, draws=draws, mutator_examples=mutator_examples,
            temperature=temperature, repeats=repeats, log=log, accept_ties=accept_ties, alpha=alpha,
        ).compile()
        # Граф делает четыре шага за попытку: разбор, мутация, оценка и решение.
        state = graph.invoke(start, {"recursion_limit": 4 * attempts + 1})

        runs[rule] = {
            "champion": state["champion"],
            "champion_scores": state["champion_scores"],
            "history": state["history"],
        }
    return runs


def evaluate_pair(bind, pair, final_tasks):
    """Считает точность двух итоговых чемпионов на одних свежих задачах."""
    repeats = pair.get("repeats", 1)
    temperature = pair["temperature"]
    seed = pair["seed"]
    # Сравниваем со стартом на тех же задачах C. Одинаковый промпт решает их один раз.
    ask = bind(temperature, seed, "holdout", "baseline")
    baseline = grade(ask, INITIAL_PROMPT, final_tasks, repeats)
    pair["baseline_accuracy"] = accuracy(baseline)
    finals = {INITIAL_PROMPT: baseline}

    for rule, state in pair["runs"].items():
        champion = state["champion"]
        if champion not in finals:
            ask = bind(temperature, seed, "holdout", rule)
            finals[champion] = grade(ask, champion, final_tasks, repeats)

        state["holdout"] = finals[champion]
        state["finalist_accuracy"] = accuracy(state["holdout"])
        state["gain"] = state["finalist_accuracy"] - pair["baseline_accuracy"]

        # Насколько точность одного и того же чемпиона упала при переходе с B на C.
        state["work_accuracy"] = mean(state["champion_scores"].values())
        state["winner_curse"] = state["work_accuracy"] - state["finalist_accuracy"]
