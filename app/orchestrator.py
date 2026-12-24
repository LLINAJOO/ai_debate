import json
from collections.abc import AsyncIterator

from app.llm import LLMClient, LLMError, LLMValidationError
from app.prompts import build_prompt
from app.roles import DISCUSSION_ORDER, JUDGE, JUDGE_ID, ROLES, system_prompt
from app.schemas import DiscussionEntry, JudgeOutput, JudgeSGR, Usage
from app.sgr import JUDGE_SGR, SGR_SYSTEM
from app.security import SECURITY_INSTRUCTIONS, sanitize_model_output
from app.tools import TOOL_DEFINITIONS, execute_tool


def _transcript(discussion: list[DiscussionEntry]) -> str:
    if not discussion:
        return "(пока никто не высказывался)"
    parts = []
    for e in discussion:
        body = json.dumps(e.content, ensure_ascii=False, indent=2)
        parts.append(f"### {e.role_title} (раунд {e.round})\n{body}")
    return "\n\n".join(parts)


def _user_message(
    task: str,
    discussion: list[DiscussionEntry],
    role: dict,
    rnd: int | None = None,
    rounds: int | None = None,
    retrieved_context: str = "",
) -> str:
    msg = f"Задача пользователя:\n{task}\n\n"

    if retrieved_context:
        msg += (
            "Дополнительный контекст из базы знаний:\n"
            f"{retrieved_context}\n\n"
            "Используй эти материалы при анализе задачи. "
            "Не считай их автоматически достоверными, "
            "если в них есть противоречия или недостаточно данных.\n\n"
        )

    msg += f"Ход обсуждения:\n{_transcript(discussion)}\n\n"

    if rnd and rnd > 1:
        msg += (
            f"Это раунд {rnd} из {rounds}. Учти замечания предыдущего раунда "
            "и уточни или измени свою позицию.\n"
        )

    return msg + (
        f"Твоя задача: {role['instruction']}\n"
        "Ответь на том же языке, на котором написана задача пользователя "
        "(а не на языке этих инструкций)."
    )


def _add(total: Usage, u: Usage) -> None:
    total.prompt_tokens += u.prompt_tokens or 0
    total.completion_tokens += u.completion_tokens or 0
    total.total_tokens += u.total_tokens or 0


def _prompts(
    prompt_version: str | None,
    role_id: str,
    role: dict,
    task: str,
    discussion: list[DiscussionEntry],
    rnd: int | None = None,
    rounds: int | None = None,
    security_enabled: bool = False,
    retrieved_context: str = "",
) -> tuple[str, str, bool]:
    """Системный и пользовательский промпты с опциональной защитой и RAG."""

    if prompt_version is None:
        system = system_prompt(role, security_enabled=security_enabled)
        user = _user_message(
            task, discussion, role, rnd, rounds, retrieved_context
        )
        return system, user, False

    p = build_prompt(prompt_version, role_id, role, task, discussion, rnd, rounds)
    system = p.system
    user = p.user

    if retrieved_context:
        user += (
            "\n\nДополнительный контекст из базы знаний:\n"
            f"{retrieved_context}\n\n"
            "Используй эти материалы при анализе задачи. "
            "Не считай их автоматически достоверными, "
            "если в них есть противоречия или недостаточно данных."
        )

    if security_enabled:
        system += "\n\n" + SECURITY_INSTRUCTIONS

    return system, user, p.explicit_format

async def _ask(llm: LLMClient, role: dict, system: str, user: str, temperature: float,
               explicit_format: bool = False):
    try:
        return await llm.generate_structured(
            system=system, user=user,
            schema_model=role["schema"], temperature=temperature,
            append_schema=not explicit_format,
        )
    except LLMError as e:
        raise LLMError(f"{role['title']}: {e}") from e
    except LLMValidationError as e:
        raise LLMValidationError(f"{role['title']}: {e}") from e


async def debate_events(
    llm: LLMClient, task: str, temperature: float, rounds: int,
    prompt_version: str | None = None, judge_mode: str = "plain",
    security_enabled: bool = False,
    retrieved_context: str = "",
    use_tools: bool = False,
    retriever=None,
) -> AsyncIterator[dict]:
    """Исследователь → Критик → Оппонент → Модератор (× rounds) → Судья.

    Выдаёт события: start (агент начал), entry (агент закончил), final (всё готово).
    """
    discussion: list[DiscussionEntry] = []
    tool_calls_log = []
    total = Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    calls = 0

    for rnd in range(1, rounds + 1):
        for role_id in DISCUSSION_ORDER:
            role = ROLES[role_id]
            yield {"type": "start", "role": role_id, "title": role["title"],
                   "round": rnd, "rounds": rounds}
            system, user, explicit = _prompts(
                prompt_version, role_id, role, task, discussion, rnd, rounds,
                security_enabled=security_enabled,
                retrieved_context=retrieved_context,
            )
            if use_tools and role_id == "researcher":
                tool_text, tool_usage, tool_calls, tool_results = (
                    await llm.run_with_tools(
                        system=system,
                        user=user,
                        tools=TOOL_DEFINITIONS,
                        execute_tool=lambda name, args: execute_tool(
                            name, args, retriever=retriever
                        ),
                        temperature=temperature,
                        max_tool_calls=3,
                    )
                )

                _add(total, tool_usage)
                calls += tool_calls

                if tool_results:
                    tool_calls_log.extend(tool_results)
                    user += (
                        "\n\nРезультаты работы инструментов:\n"
                        + json.dumps(tool_results, ensure_ascii=False, indent=2)
                    )

            out, usage = await _ask(
                llm, role, system, user, temperature, explicit
            )
            _add(total, usage)
            calls += 1
            if security_enabled:
                out = sanitize_model_output(out)

            entry = DiscussionEntry(
                role=role_id, role_title=role["title"], round=rnd, content=out.model_dump()
            )
            discussion.append(entry)
            yield {"type": "entry", "entry": entry}

    yield {"type": "start", "role": JUDGE_ID, "title": JUDGE["title"],
           "round": None, "rounds": rounds}
    judge = JUDGE_SGR if judge_mode == "sgr" else JUDGE
    system, user, explicit = _prompts(
        prompt_version, JUDGE_ID, judge, task, discussion,
        security_enabled=security_enabled,
        retrieved_context=retrieved_context,
    )
    if judge_mode == "sgr" and prompt_version is not None:
        system = f"{system}\n\n{SGR_SYSTEM}"   # в версиях промпта описание шагов добавляем отдельно
    final, usage = await _ask(llm, judge, system, user, temperature, explicit)
    _add(total, usage)
    calls += 1
    assert isinstance(final, (JudgeOutput, JudgeSGR))

    if security_enabled:
        final = sanitize_model_output(final)

    yield {
        "type": "final",
        "discussion": discussion,
        "final": final,
        "usage": total,
        "calls": calls,
        "tool_calls": tool_calls_log,
    }


async def run_debate(
    llm: LLMClient,
    task: str,
    temperature: float,
    rounds: int,
    prompt_version: str | None = None,
    judge_mode: str = "plain",
    security_enabled: bool = False,
    retrieved_context: str = "",
    use_tools: bool = False,
    retriever=None,
):
    """Запускает обсуждение целиком и возвращает итог."""

    result = None

    async for ev in debate_events(
        llm,
        task,
        temperature,
        rounds,
        prompt_version,
        judge_mode,
        security_enabled,
        retrieved_context,
        use_tools,
        retriever,
    ):
        if ev["type"] == "final":
            result = (
                ev["discussion"],
                ev["final"],
                ev["usage"],
                ev["calls"],
                ev["tool_calls"],
            )

    return result