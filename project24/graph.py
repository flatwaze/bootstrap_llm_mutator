"""Одна попытка в графе: меняем инструкцию, проверяем на B и решаем, оставить ли её."""

import logging
import random
from statistics import mean
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from typing_extensions import NotRequired

from .evaluation import grade, sample_examples, solve_task, solve_tasks
from .experiment_log import trial_record
from .gates import compare_scores
from .model_calls import Ask, ModelCallError, ask_critic, ask_mutator

logger = logging.getLogger(__name__)


class SearchState(TypedDict):

    champion: str  # Лучшая инструкция на текущем шаге.
    champion_scores: dict[str, float]  # Баллы на B по ID задачи.
    solutions: list[dict]  # Все решения чемпиона на A с эталонными решениями.
    feedback: NotRequired[str]  # Что критик предлагает исправить и почему.
    candidate: NotRequired[str]  # Новая инструкция от мутатора.
    candidate_scores: NotRequired[dict[str, float]]
    history: list[dict]  # Решения по предыдущим попыткам.


def champion_status(history):
    # При ничьей промпт поменялся, но улучшения мы не наблюдали.
    for trial in reversed(history):
        if trial["accepted"]:
            if trial["neutral_move"]:
                return "Accuracy stayed the same after the last edit."
            return "The last edit improved accuracy."
    return "This is the initial prompt."


class SearchGraph:
    """Мутация на датасете A, оценка и решение на рабочем наборе B."""

    def __init__(
        self, ask: Ask, mutation_tasks, work, *, rule, attempts, seed, draws,
        mutator_examples=3, repeats=1, accept_ties=False, temperature=0.0, log=None, alpha=0.05,
    ):
        """Настройки одного прогона поиска.

        ask --- общий вызов модели для любой из ролей.
        mutation_tasks --- набор A для разбора ошибок чемпиона.
        work --- набор B для парного сравнения чемпиона и кандидата.
        rule --- выбранная стратегия для обновления кандидата, `mean` или `bootstrap`.
        repeats --- сколько раз решаем каждую задачу.
        attempts --- сколько мутаций попробовать за прогон.
        seed --- сид.
        alpha --- нижний квантиль бутстрэпа (0.10 для уровня 90%).
        draws --- сколько раз перевыбрать набор разностей при расчёте бутстрэпа.
        mutator_examples --- максимум ошибок из A, передаваемых в запрос критика.
        accept_ties --- разрешить смену инструкции при одинаковой точности на B.
        temperature --- температура решателя, которую записываем в журнал.
        log --- функция записи скоров и ошибок. Можно передать None.
        """

        self.repeats = repeats
        self.ask = ask
        self.tasks = {task["id"]: task for task in work}
        self.rule = rule
        self.accept_ties = accept_ties
        self.attempts = attempts
        self.seed = seed
        self.rng = random.Random(seed)
        self.draws = draws
        self.alpha = alpha
        self.log = log
        self.run_info = {"temperature": temperature, "seed": seed, "rule": rule}

        self.mutation_tasks = mutation_tasks
        self.mutator_examples = mutator_examples

    def compile(self):
        graph = StateGraph(SearchState)

        graph.add_sequence([self.critic, self.mutator, self.eval, self.decide])
        graph.add_edge(START, "critic")
        graph.add_conditional_edges("decide", self.check_attempts, ["critic", END])

        return graph.compile()

    def critic(self, state: SearchState) -> dict:
        # После отказа не тратим запросы на повторное решение A.
        solutions = state["solutions"]
        if state["history"] and state["history"][-1]["accepted"]:
            solutions = grade(self.ask, state["champion"], self.mutation_tasks, self.repeats)

        # Даже если чемпион остался тем же, заново выбираем примеры для критика.
        mistakes, success = sample_examples(solutions, self.rng, self.mutator_examples)

        # Передаём только сводку по B. Условия и ответы из B критик не видит.
        previous = []
        for trial in state["history"]:
            if trial["accepted"] is None:
                continue
            previous.append({
                "prompt": trial["candidate"],
                "accuracy": mean(row["exact"] for row in trial["candidate_scores"]),
                "previous_accuracy": mean(row["exact"] for row in trial["champion_scores"]),
                "fixed": trial["fixed"], "broken": trial["broken"],
                "accepted": trial["accepted"],
            })

        feedback = ask_critic(self.ask, state["champion"], mistakes, success, previous,
                              status=champion_status(state["history"]))
        return {"feedback": feedback, "solutions": solutions}

    def mutator(self, state: SearchState) -> dict:
        tried = [trial["candidate"] for trial in state["history"]]
        candidate = ask_mutator(self.ask, state["champion"], state["feedback"], tried)
        return {"candidate": candidate}

    def eval(self, state: SearchState) -> dict:
        champion_scores = state["champion_scores"].copy()
        # Если мутатор повторил текущую инструкцию, её оценки у нас уже есть.
        if state["candidate"] == state["champion"]:
            return {"candidate_scores": champion_scores}

        candidate_scores = {}

        for task, result in solve_tasks(self.ask, state["candidate"], self.tasks.values(), self.repeats):
            task_id = task["id"]
            version = "baseline"
            try:
                # После ошибки на прошлой попытке у чемпиона может быть пропуск по задаче.
                if task_id not in champion_scores:
                    champion_scores[task_id] = solve_task(self.ask, state["champion"], task, self.repeats)["exact"]

                version = "candidate"
                candidate_scores[task_id] = result.result()["exact"]
            except ModelCallError as error:
                # Из пропущенной пары не получится разность.

                if self.log is None:
                    logger.warning("Skipped task pair %s (%s): %s", task_id, version, error)
                else:
                    self.log({"phase": "selection", **self.run_info, "event": "skipped_pair", "task_id": task_id,
                              "version": version, "error": str(error)})

        return {"champion_scores": champion_scores, "candidate_scores": candidate_scores}

    def decide(self, state: SearchState) -> dict:
        decision = compare_scores(
            state["champion_scores"],
            state["candidate_scores"],
            rule=self.rule,
            seed=self.seed,
            draws=self.draws, alpha=self.alpha,
        )

        # Ничья — равенство средних, а не нулевой квантиль бутстрэпа.
        tied = decision["mean_difference"] == 0
        changed = state["candidate"].strip() != state["champion"].strip()
        decision["neutral_move"] = self.accept_ties and tied and changed
        if not changed:
            decision["accepted"] = False
        if decision["neutral_move"]:
            decision["accepted"] = True

        trial = trial_record(state, decision)

        if self.log is not None:
            self.log({"phase": "search", **self.run_info, "event": "trial", "trial": trial})

        update = {"history": [*state["history"], trial]}

        # Обновление чемпиона.
        if decision["accepted"]:
            update.update(champion=state["candidate"], champion_scores=state["candidate_scores"])

        return update

    def check_attempts(self, state: SearchState):
        return "critic" if len(state["history"]) < self.attempts else END

