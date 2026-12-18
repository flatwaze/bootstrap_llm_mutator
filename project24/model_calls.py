"""Запросы к модели для критика, мутатора и решателя."""

from collections.abc import Callable

# Второе поле ответа сообщает, почему модель закончила генерацию.
Reply = tuple[str, str | None]
Ask = Callable[[str, dict], Reply]


class ModelCallError(ValueError):
    """Сбой отдельного запроса или непригодный ответ модели."""


ROLE_INSTRUCTIONS = {
    "critic": (
        "Compare mistakes with reference solutions. Allow other valid methods. "
        "Check reasoning and unfinished answers. Verify the last line is FINAL: <number> "
        "(integer, decimal or fraction, no units or markup). "
        "Report any format error even if the number is correct. If format_issue is present, explain it. "
        "Look for a rule in the current prompt that caused the problem. "
        "Review previous attempts. Avoid repeating ineffective changes. "
        "If accuracy fell, briefly explain which edit may have hurt and why. "
        "Treat causes as hypotheses. Rejection alone does not mean accuracy fell. "
        "Preserve steps that worked in the successful example. "
        "Briefly explain the cause and recommend ONE edit: remove or rewrite a harmful rule, "
        "or add a missing one. Quote any rule you remove or rewrite. Do not invent errors."
    ),

    "mutator": (
        "Apply the recommended edit to the current prompt. Keep unrelated steps unchanged. "
        "Return only the complete revised prompt in plain English, without headings or commentary."
    ),

    "solver": (
        "Solve the problem using the supplied strategy. "
        "Use brief working. End with exactly one plain line FINAL: <number>. Use an integer, decimal or fraction without units, commas, Markdown or LaTeX."
    ),
}

ROLE_TEMPERATURE = {"critic": 0.3, "mutator": 1.0, "solver": 0.0}
MAX_TOKENS = {"critic": 4096, "mutator": 512, "solver": 512}


def ask_critic(ask: Ask, prompt: str, mistakes: list, success=None, previous_attempts=(), status="Initial prompt") -> str:
    # Критик видит решения на A и сводку прошлых попыток на B.
    request = {"prompt": prompt, "prompt_history": status, "mistakes": mistakes}
    if success:
        request["successful_example"] = success
    if previous_attempts:
        request["previous_attempts"] = previous_attempts

    # Отдельно показываем критику строку, которую не удалось прочитать.
    for mistake in mistakes:
        if mistake.get("error") == "invalid_final":
            request["format_issue"] = {
                "last_line": mistake["answer"].strip().splitlines()[-1],
                "expected_format": "FINAL: <number>",
                "failures": mistake["format_errors"],
            }
            break

    feedback, _ = ask("critic", request)
    return feedback.strip()


def ask_mutator(ask: Ask, prompt: str, feedback: str, tried=()) -> str:
    request = {"prompt": prompt, "feedback": feedback}

    # Мутатор возвращает весь промпт, поэтому может убрать или заменить старое правило.
    for _ in range(2):
        text, _ = ask("mutator", request)
        candidate = text.strip()
        if candidate and candidate != prompt and candidate not in tried:
            return candidate
        request["retry"] = "That version was already tried. Express the edit differently."

    # Если модель дважды повторилась, не выдаём повтор за новую мутацию.
    return prompt


def ask_solver(ask: Ask, prompt: str, task_id: str, question: str, repeat=0) -> Reply:
    request = {
        "id": task_id,
        "task": question,
        "repeat": repeat,
        "strategy": prompt,
    }

    return ask("solver", request)
