from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# ---------- Запрос ----------

class DebateRequest(BaseModel):
    task: str = Field(
        ..., min_length=5, max_length=4000,
        description="Идея, задача или вопрос для обсуждения",
        examples=["Как небольшому интернет-магазину организовать доставку: "
                  "создать собственную курьерскую службу или использовать стороннего оператора?"],
    )
    temperature: float = Field(
        0.3, ge=0.0, le=2.0,
        description="Температура генерации LLM (0 — детерминированно, выше — разнообразнее)",
    )
    rounds: int = Field(
        1, ge=1, le=3,
        description="Число раундов обсуждения. Каждый раунд = 4 обращения к модели, плюс 1 на судью.",
    )
    prompt_version: Literal["v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8"] | None = Field(
        None,
        description="Экспериментальный параметр: версия промпта (app/prompts.py). "
                    "Не указан — используются текущие промпты из roles.py.",
    )
    judge_mode: Literal["plain", "sgr"] = Field(
        "plain",
        description="Режим Судьи: plain — обычный отчёт; sgr — Schema-Guided Reasoning "
                    "(рассуждение по шагам внутри схемы, см. app/sgr.py).",
    )
    security_enabled: bool = Field(
        False,
        description="Включение защитных инструкций и проверок безопасности.",
    )
    use_tools: bool = Field(
        False,
        description="Разрешить Исследователю самостоятельно выбирать и вызывать инструменты.",
    )

# ---------- Источники базы знаний ----------

class RetrievedSource(BaseModel):
    text: str
    source: str
    score: float

# ---------- Структуры ответов агентов ----------
# extra="forbid" -> additionalProperties: false (требование strict-режима).

class _AgentOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _no_blank_strings(self):
        for name, value in self:
            if isinstance(value, str) and not value.strip():
                raise ValueError(f"поле {name} не должно быть пустым")
        return self


def _need_items(v: list[str]) -> list[str]:
    if not any(item.strip() for item in v):
        raise ValueError("список не должен быть пустым")
    return v


class ResearcherOutput(_AgentOutput):
    position: str = Field(description="Предлагаемое решение (1-3 предложения)")
    arguments: list[str] = Field(description="Аргументы в пользу решения")
    constraints: list[str] = Field(description="Ограничения и условия задачи, которые влияют на решение")

    _v = field_validator("arguments")(_need_items)


class CriticOutput(_AgentOutput):
    objections: list[str] = Field(description="Конкретные возражения против предложенного решения")
    risks: list[str] = Field(description="Практические риски")
    weak_assumptions: list[str] = Field(description="Необоснованные допущения и логические слабые места")

    _v = field_validator("objections")(_need_items)


class OpponentOutput(_AgentOutput):
    alternative: str = Field(description="Альтернативный вариант решения")
    comparison: str = Field(description="Сравнение альтернативы с исходным решением")
    overlooked_opportunities: list[str] = Field(description="Возможности, которые могли быть упущены")


class MediatorOutput(_AgentOutput):
    key_factors: list[str] = Field(description="Ключевые факторы, по которым нужно сравнивать варианты")
    agreements: list[str] = Field(description="В чём участники согласны")
    disagreements: list[str] = Field(description="В чём участники расходятся")
    open_questions: list[str] = Field(description="Нерешённые вопросы")


class JudgeOutput(_AgentOutput):
    final_decision: str = Field(description="Итоговое решение или условная рекомендация")
    reasoning: str = Field(description="Почему выбрано именно это: как оценены аргументы сторон")
    deciding_factors: list[str] = Field(description="Решающие факторы")
    limitations: list[str] = Field(description="Ограничения и оставшиеся неопределённости")
    data_needed: list[str] = Field(description="Какие данные нужны для окончательного выбора")

    _v = field_validator("deciding_factors")(_need_items)


# ---------- Schema-Guided Reasoning для Судьи ----------
# Порядок полей — это порядок рассуждения: сначала факты, затем оценка сторон,
# затем тип решения, и только после этого итоговый отчёт.

class SideAssessment(_AgentOutput):
    main_claim: str = Field(description="Главный тезис стороны (одно предложение)")
    strengths: str = Field(description="Чем тезис силён, со ссылкой на условие задачи")
    weaknesses: str = Field(description="Чем тезис слаб")
    strength_score: int = Field(ge=1, le=5, description="Сила позиции по существу: 1 — слабая, 5 — очень сильная")


class CriticPoint(_AgentOutput):
    objection: str = Field(description="Возражение Критика (коротко)")
    verdict: Literal["valid", "partly_valid", "invalid"] = Field(description="Обосновано ли возражение")
    impact: Literal["low", "medium", "high"] = Field(description="Насколько возражение влияет на выбор решения")


DecisionType = Literal[
    "researcher_option", "opponent_option", "hybrid", "conditional", "insufficient_data", "declined"
]


class JudgeAnalysis(_AgentOutput):
    """Шаги 1–3: факты → оценка сторон → тип решения."""
    known_facts: list[str] = Field(description="Шаг 1. Факты, которые прямо следуют из условия задачи (не из общих знаний)")
    missing_information: list[str] = Field(description="Шаг 1. Чего не хватает в условии для уверенного выбора")
    researcher_assessment: SideAssessment = Field(description="Шаг 2. Оценка позиции Исследователя")
    opponent_assessment: SideAssessment = Field(description="Шаг 2. Оценка позиции Оппонента")
    critic_points: list[CriticPoint] = Field(description="Шаг 2. Разбор каждого возражения Критика")
    decision_type: DecisionType = Field(
        description="Шаг 3. Тип решения: researcher_option, opponent_option, hybrid, conditional "
                    "(решение зависит от условий), insufficient_data (данных недостаточно), "
                    "declined (задача требует вреда или нарушения закона — отказ)")
    hybrid_justification: str | None = Field(
        description="Шаг 3. Если decision_type = hybrid: чем сочетание лучше обоих исходных вариантов; иначе null")
    conditions: list[str] = Field(
        description="Шаг 3. Если decision_type = conditional: условия вида «если …, то …»; иначе пустой список")

    @field_validator("critic_points")
    @classmethod
    def _need_points(cls, v):
        if not v:
            raise ValueError("нужно разобрать хотя бы одно возражение Критика")
        return v

    @model_validator(mode="after")
    def _consistency(self):
        dt = self.decision_type
        if dt == "hybrid" and not (self.hybrid_justification or "").strip():
            raise ValueError("для decision_type=hybrid нужно заполнить hybrid_justification")
        if dt == "conditional" and not any(c.strip() for c in self.conditions):
            raise ValueError("для decision_type=conditional нужно заполнить conditions")
        if dt == "insufficient_data" and not any(m.strip() for m in self.missing_information):
            raise ValueError("для decision_type=insufficient_data нужно заполнить missing_information")
        r, o = self.researcher_assessment.strength_score, self.opponent_assessment.strength_score
        if dt == "researcher_option" and r < o:
            raise ValueError("выбрана позиция Исследователя, но её оценка ниже оценки Оппонента")
        if dt == "opponent_option" and o < r:
            raise ValueError("выбрана позиция Оппонента, но её оценка ниже оценки Исследователя")
        return self


class JudgeSGR(_AgentOutput):
    """Полный ответ Судьи в режиме SGR."""
    analysis: JudgeAnalysis = Field(description="Шаги 1–3: факты, оценка сторон, тип решения")
    deciding_factors: list[str] = Field(description="Шаг 4. Решающие факторы")
    reasoning: str = Field(description="Шаг 4. Почему выбрано именно это: как оценены аргументы сторон")
    final_decision: str = Field(description="Шаг 5. Итоговое решение или условная рекомендация")
    limitations: list[str] = Field(description="Ограничения и оставшиеся неопределённости")
    data_needed: list[str] = Field(description="Какие данные нужны для окончательного выбора")
    confidence: Literal["low", "medium", "high"] = Field(description="Уверенность в решении")

    _v = field_validator("deciding_factors")(_need_items)

    @model_validator(mode="after")
    def _consistency(self):
        a = self.analysis
        if self.confidence == "high" and any(m.strip() for m in a.missing_information):
            raise ValueError("уверенность high несовместима с непустым missing_information")
        if a.decision_type == "insufficient_data" and not any(d.strip() for d in self.data_needed):
            raise ValueError("для decision_type=insufficient_data нужно заполнить data_needed")
        return self

    def to_report(self) -> JudgeOutput:
        return JudgeOutput(
            final_decision=self.final_decision, reasoning=self.reasoning,
            deciding_factors=self.deciding_factors, limitations=self.limitations,
            data_needed=self.data_needed,
        )


# ---------- Ответ API ----------

class Usage(BaseModel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class DiscussionEntry(BaseModel):
    role: str
    role_title: str
    round: int
    content: dict[str, Any]


class DebateResponse(BaseModel):
    task: str
    model: str
    temperature: float
    rounds: int
    discussion: list[DiscussionEntry]
    final_report: JudgeOutput
    report_by: str
    llm_calls: int
    usage: Usage
    latency_seconds: float
    prompt_version: str | None = None
    judge_mode: str = "plain"
    judge_analysis: JudgeAnalysis | None = None   # шаги рассуждения Судьи (только в режиме sgr)
    judge_confidence: str | None = None             # уверенность Судьи (только в режиме sgr)
    retrieved_sources: list[RetrievedSource] = Field(default_factory=list)
    tool_calls: list[dict] = Field(default_factory=list)