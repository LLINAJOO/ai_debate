import json

import pytest

from app.orchestrator import _user_message
from app.prompts import VERSIONS, build_prompt, version_number
from app.roles import DISCUSSION_ORDER, JUDGE, JUDGE_ID, ROLES
from app.schemas import DiscussionEntry

from test_debate import OUT, good_run, client_factory  # noqa: F401

ALL = {**ROLES, JUDGE_ID: JUDGE}


def _discussion():
    return [DiscussionEntry(role=r, role_title=ROLES[r]["title"], round=1, content=OUT[r])
            for r in DISCUSSION_ORDER]


@pytest.mark.parametrize("rnd,rounds", [(None, None), (1, 1), (2, 2)])
def test_user_message_never_none(rnd, rounds):
    """Защита от ошибки с отступом: функция всегда возвращает строку."""
    for role in ALL.values():
        msg = _user_message("Свой курьер или подрядчик?", _discussion(), role, rnd, rounds)
        assert isinstance(msg, str) and "Свой курьер или подрядчик?" in msg


def test_v0_is_frozen_original_prompt():
    """v0 — исходный промпт (до всех правок) должен оставаться неизменным."""
    p = build_prompt("v0", "critic", ROLES["critic"], "Задача", [], 1, 1)
    assert p.system == (
        "Ты — Критик. Проверь предложенное решение на логические ошибки, противоречия, "
        "необоснованные допущения и практические риски. Приводи конкретные аргументы, "
        "а не возражай без объяснения. Пиши кратко и структурно: в текстовых полях 1–3 "
        "предложения, в списках 3–5 пунктов, каждый пункт — одно короткое предложение "
        "(до 20 слов), без вступлений и повторов. Не выдумывай факты и цифры: если данных "
        "не хватает, прямо скажи об этом. Отвечай на том же языке, на котором "
        "сформулирована задача."
    )
    assert p.user == ("Задача пользователя:\nЗадача\n\nХод обсуждения:\n"
                      "(пока никто не высказывался)\n\n"
                      "Твоя задача: Критически проверь решение Исследователя.")
    assert p.explicit_format is False


def test_every_version_builds_for_every_role():
    disc = _discussion()
    for v in VERSIONS:
        for rid, role in ALL.items():
            p = build_prompt(v, rid, role, "Свой курьер или подрядчик?", disc, 2, 2)
            assert p.system.strip() and p.user.strip()


def test_practices_appear_cumulatively():
    disc = _discussion()
    role = ROLES["critic"]
    get = lambda v: build_prompt(v, "critic", role, "Задача", disc, 1, 1)
    assert "Цель системы" not in get("v0").system and "Цель системы" in get("v1").system
    assert "Требования:" in get("v2").system and "Пиши кратко и структурно" not in get("v2").system
    assert "риск-менеджер" in get("v3").system and "риск-менеджер" not in get("v2").system
    assert "У участников нет доступа" in get("v4").system
    assert "Входные данные приходят в формате JSON" in get("v5").system
    assert get("v5").user.startswith("Входные данные (JSON):")
    json.loads(get("v5").user.split("```json\n")[1].split("\n```")[0])
    assert "response_format" not in get("v5").system and "Формат ответа" in get("v6").system
    assert get("v6").explicit_format and not get("v5").explicit_format
    assert "<role>" not in get("v6").system and "<role>" in get("v7").system
    assert "<input>" in get("v7").user and "<instruction>" in get("v7").user
    assert "по шагам" in get("v8").system and "<steps>" in get("v8").system
    assert "<steps>" not in get("v7").system


def test_unknown_version():
    with pytest.raises(ValueError):
        version_number("v9")


def test_prompt_version_passed_through_api(client_factory):  # noqa: F811
    client, fake = client_factory(good_run())
    r = client.post("/debate", json={"task": "Свой курьер или подрядчик?", "prompt_version": "v7"})
    assert r.status_code == 200 and r.json()["prompt_version"] == "v7"
    assert "<role>" in fake.calls[0]["messages"][0]["content"]
    assert "<input>" in fake.calls[1]["messages"][1]["content"]


def test_without_version_uses_current_roles(client_factory):  # noqa: F811
    client, fake = client_factory(good_run())
    r = client.post("/debate", json={"task": "Свой курьер или подрядчик?"})
    assert r.json()["prompt_version"] is None
    assert fake.calls[0]["messages"][0]["content"].startswith("Ты — Исследователь")
    assert fake.calls[0]["messages"][1]["content"]  # пользовательское сообщение не пустое


def test_explicit_format_skips_schema_dump(client_factory):  # noqa: F811
    task = "Свой курьер или подрядчик?"
    client, fake = client_factory(good_run() + good_run(), mode="json_object")
    client.post("/debate", json={"task": task, "prompt_version": "v5"})
    client.post("/debate", json={"task": task, "prompt_version": "v6"})
    v5_first, v6_first = fake.calls[0]["messages"][0]["content"], fake.calls[5]["messages"][0]["content"]
    assert "Верни ТОЛЬКО валидный JSON-объект" in v5_first
    assert "Верни ТОЛЬКО валидный JSON-объект" not in v6_first
    assert "Формат ответа" in v6_first
