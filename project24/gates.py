""" Стратегии обновления кандидата. """

import math
import random
from statistics import mean

RULES = ("mean", "bootstrap")


def bootstrap_lower(differences: list[float], rng: random.Random, draws: int, alpha=0.05) -> float:
    samples = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(draws))

    # Для односторонней границы 90% берём нижний 10-й процентиль.
    return samples[math.ceil(alpha * draws) - 1]


def compare_scores(champion_scores, candidate_scores, *, rule, seed, draws, alpha=0.05) -> dict:
    differences = [score - champion_scores[task_id] for task_id, score in candidate_scores.items()]

    if not differences:
        return {"mean_difference": None, "bootstrap_lower": None, "accepted": None}

    avg = round(mean(differences), 12)
    lower = round(bootstrap_lower(differences, random.Random(seed), draws, alpha), 12)
    accepted = avg > 0 if rule == "mean" else lower > 0

    return {"fixed": sum(d > 0 for d in differences), "broken": sum(d < 0 for d in differences),
            "mean_difference": avg,
            "bootstrap_lower": lower,
            "accepted": accepted
            }
