import copy
import json

import pytest
from pydantic import ValidationError

from app.prompts import build_prompt, format_block
from app.roles import ROLES
from app.schemas import (CriticOutput, JudgeAnalysis, JudgeSGR, DiscussionEntry)
from app.sgr import JUDGE_SGR, SGR_SYSTEM

from test_debate import OUT, ORDER, good_run, client_factory  # noqa: F401

SGR_OK = {
    "analysis": {
        "known_facts": ["Магазин небольшой", "Нужна доставка"],
        "missing_information": ["Число заказов в день"],
        "researcher_assessment": {
            "main_claim": "Начать со стороннего оператора", "strengths": "Низкие стартовые расходы",
            "weaknesses": "Рост тарифов при масштабировании", "strength_score": 4},
        "opponent_assessment": {
            "main_claim": "Гибридная модель", "strengths": "Дешевле при росте",
            "weaknesses": "Сложнее в управлении", "strength_score": 3},
        "critic_points": [
            {"objection": "Меньше контроля качества", "verdict": "partly_valid", "impact": "medium"}],
        "decision_type": "researcher_option",
        "hybrid_justification": None,
        "conditions": [],
    },
    "deciding_factors": ["Объём заказов"],
    "reasoning": "Оператор снижает риск на старте; контроль качества решается договором.",
    "final_decision": "Начать со сторонней службы.",
    "limitations": ["Нет данных о тарифах"],
    "data_needed": ["Число заказов в день"],
    "confidence": "medium",
}


def sgr(**changes):
    d = copy.deepcopy(SGR_OK)
    for path, value in changes.items():
        keys = path.split("__")
        t = d
        for k in keys[:-1]:
            t = t[k]
        t[keys[-1]] = value
    return d


def test_field_order_is_reasoning_order():
    assert list(JudgeSGR.model_fields) == [
        "analysis", "deciding_factors", "reasoning", "final_decision",
        "limitations", "data_needed", "confidence"]
    assert list(JudgeAnalysis.model_fields)[:5] == [
        "known_facts", "missing_information", "researcher_assessment",
        "opponent_assessment", "critic_points"]


def test_valid_sgr_and_to_report():
    out = JudgeSGR.model_validate(SGR_OK)
    rep = out.to_report()
    assert rep.final_decision == "Начать со сторонней службы."
    assert rep.deciding_factors == ["Объём заказов"]


@pytest.mark.parametrize("changes", [
    {"analysis__decision_type": "hybrid"},                                   # гибрид без обоснования
    {"analysis__decision_type": "conditional"},                              # условное без условий
    {"analysis__decision_type": "opponent_option"},                          # выбрана слабая сторона (3 < 4)
    {"analysis__decision_type": "insufficient_data", "analysis__missing_information": []},
    {"confidence": "high"},                                                  # high при missing_information
    {"analysis__researcher_assessment__strength_score": 0},                  # вне диапазона 1–5
    {"analysis__researcher_assessment__strength_score": 6},
    {"analysis__critic_points": []},
    {"analysis__critic_points": [{"objection": "x", "verdict": "bad", "impact": "low"}]},
    {"analysis__decision_type": "unknown_type"},
    {"deciding_factors": []},
    {"final_decision": "   "},
])
def test_invalid_sgr_rejected(changes):
    with pytest.raises(ValidationError):
        JudgeSGR.model_validate(sgr(**changes))


def test_extra_fields_forbidden():
    d = sgr()
    d["bonus"] = "x"
    with pytest.raises(ValidationError):
        JudgeSGR.model_validate(d)


def test_hybrid_and_conditional_valid_when_justified():
    JudgeSGR.model_validate(sgr(
        analysis__decision_type="hybrid",
        analysis__hybrid_justification="Снимает риск обоих вариантов на старте."))
    JudgeSGR.model_validate(sgr(
        analysis__decision_type="conditional",
        analysis__conditions=["Если заказов больше 100 в день, перейти на своих курьеров"]))


def test_sgr_prompt_mentions_steps_and_rules():
    assert "по порядку сверху вниз" in JUDGE_SGR["system"]
    assert "hybrid_justification" in SGR_SYSTEM and "confidence" in SGR_SYSTEM


def test_format_block_nested_schema_uses_json_schema():
    block = format_block(JudgeSGR, delimiters=False)
    assert "analysis" in block and "strength_score" in block
    flat = format_block(CriticOutput, delimiters=False)
    assert '"objections": [' in flat and "$defs" not in flat    # плоские схемы — как раньше


@pytest.mark.parametrize("version", ["v2", "v6", "v7", "v8"])
def test_builder_works_with_sgr_schema(version):
    disc = [DiscussionEntry(role=r, role_title=ROLES[r]["title"], round=1, content=OUT[r])
            for r in ORDER]
    p = build_prompt(version, "judge", JUDGE_SGR, "Задача", disc)
    assert p.system.strip() and p.user.strip()


def _judge_sgr_json(**changes):
    return json.dumps(sgr(**changes), ensure_ascii=False)


def test_api_plain_mode_unchanged(client_factory):  # noqa: F811
    client, _ = client_factory(good_run())
    body = client.post("/debate", json={"task": "Свой курьер или подрядчик?"}).json()
    assert body["judge_mode"] == "plain" and body["judge_analysis"] is None
    assert body["judge_confidence"] is None


def test_api_sgr_mode_returns_analysis_and_report(client_factory):  # noqa: F811
    contents = good_run()[:-1] + [_judge_sgr_json()]
    client, fake = client_factory(contents)
    r = client.post("/debate", json={"task": "Свой курьер или подрядчик?", "judge_mode": "sgr"})
    assert r.status_code == 200
    body = r.json()
    assert body["judge_mode"] == "sgr" and body["judge_confidence"] == "medium"
    assert body["judge_analysis"]["decision_type"] == "researcher_option"
    assert body["final_report"]["final_decision"] == "Начать со сторонней службы."
    assert "по порядку сверху вниз" in fake.calls[-1]["messages"][0]["content"]
    # другим агентам режим судьи не мешает
    assert "по порядку сверху вниз" not in fake.calls[0]["messages"][0]["content"]


def test_api_sgr_with_prompt_version(client_factory):  # noqa: F811
    contents = good_run()[:-1] + [_judge_sgr_json()]
    client, fake = client_factory(contents, mode="json_object")
    r = client.post("/debate", json={"task": "Свой курьер или подрядчик?",
                                     "judge_mode": "sgr", "prompt_version": "v7"})
    assert r.status_code == 200
    system = fake.calls[-1]["messages"][0]["content"]
    assert "<role>" in system and "по порядку сверху вниз" in system


def test_api_sgr_retries_on_inconsistent_answer(client_factory):  # noqa: F811
    bad = _judge_sgr_json(analysis__decision_type="hybrid")          # гибрид без обоснования
    contents = good_run()[:-1] + [bad, _judge_sgr_json()]
    client, fake = client_factory(contents, retries=1)
    r = client.post("/debate", json={"task": "Свой курьер или подрядчик?", "judge_mode": "sgr"})
    assert r.status_code == 200 and len(fake.calls) == 6             # 4 агента + судья дважды
    assert r.json()["judge_analysis"]["decision_type"] == "researcher_option"


def test_api_sgr_502_if_always_inconsistent(client_factory):  # noqa: F811
    bad = _judge_sgr_json(analysis__decision_type="hybrid")
    client, _ = client_factory(good_run()[:-1] + [bad, bad], retries=1)
    r = client.post("/debate", json={"task": "Свой курьер или подрядчик?", "judge_mode": "sgr"})
    assert r.status_code == 502


def test_stream_returns_sgr_fields(client_factory):  # noqa: F811
    client, _ = client_factory(good_run()[:-1] + [_judge_sgr_json()])
    with client.stream("POST", "/debate/stream",
                       json={"task": "Свой курьер или подрядчик?", "judge_mode": "sgr"}) as r:
        events = [json.loads(line) for line in r.iter_lines() if line]
    result = [e for e in events if e["type"] == "result"][0]["data"]
    assert result["judge_analysis"]["decision_type"] == "researcher_option"
