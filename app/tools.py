import ast
import json
import math
import operator
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


# Общие настройки моделей: запрещаем неизвестные поля
class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


# 1. SEARCH KNOWLEDGE

class SearchKnowledgeInput(ToolInput):
    query: str = Field(min_length=2, max_length=500)
    top_k: int = Field(default=3, ge=1, le=5)


class SearchResult(BaseModel):
    text: str
    source: str
    score: float


class SearchKnowledgeOutput(BaseModel):
    results: list[SearchResult]


# 2. CALCULATE

class CalculateInput(ToolInput):
    expression: str = Field(min_length=1, max_length=200)


class CalculateOutput(BaseModel):
    expression: str
    result: float


def safe_calculate(expression: str) -> float:
    """Вычисляет арифметическое выражение без выполнения произвольного кода."""

    allowed_operations = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }

    def evaluate(node: ast.AST) -> float:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("Разрешены только числа")

            if abs(node.value) > 1_000_000_000:
                raise ValueError("Слишком большое число")

            return float(node.value)

        if isinstance(node, ast.BinOp):
            operation = allowed_operations.get(type(node.op))

            if operation is None:
                raise ValueError("Недопустимая операция")

            left = evaluate(node.left)
            right = evaluate(node.right)

            if isinstance(node.op, ast.Pow) and abs(right) > 10:
                raise ValueError("Слишком большая степень")

            result = operation(left, right)

            if not math.isfinite(result) or abs(result) > 1e15:
                raise ValueError("Результат выходит за допустимые пределы")

            return float(result)

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value

        raise ValueError("Недопустимое выражение")

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("Некорректное математическое выражение") from exc

    if sum(1 for _ in ast.walk(tree)) > 30:
        raise ValueError("Слишком сложное выражение")

    return evaluate(tree.body)


# 3. ANALYZE TEXT

class AnalyzeTextInput(ToolInput):
    text: str = Field(min_length=1, max_length=10000)


class AnalyzeTextOutput(BaseModel):
    char_count: int
    word_count: int
    sentence_count: int
    line_count: int


def analyze_text(text: str) -> AnalyzeTextOutput:
    words = re.findall(r"\b[\w'-]+\b", text, flags=re.UNICODE)
    sentences = [
        part for part in re.split(r"[.!?]+", text)
        if part.strip()
    ]

    return AnalyzeTextOutput(
        char_count=len(text),
        word_count=len(words),
        sentence_count=len(sentences),
        line_count=len(text.splitlines()),
    )


# Описание инструментов для Function Calling

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": (
                "Ищет сведения во внутренней базе знаний AI Debate Lab. "
                "Используй, когда пользователь просит найти информацию "
                "в материалах проекта, документации или базе знаний. "
                "Примеры: найти принципы многоагентных систем, "
                "найти сведения о prompt injection, найти материалы "
                "о безопасности AI-агентов. "
                "Не используй для общих вопросов, на которые можно ответить "
                "без обращения к базе. Обычно достаточно одного вызова. "
                "Не повторяй поиск, если первый вызов уже вернул подходящие материалы."
            ),
            "parameters": SearchKnowledgeInput.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "Выполняет безопасные арифметические вычисления. "
                "ОБЯЗАТЕЛЬНО используй этот инструмент для любых расчётов, "
                "даже простых, вместо вычисления в уме. "
                "Примеры: умножение количества товаров на цену, "
                "расчёт процентов, суммы, разницы, среднего значения, "
                "количества предметов в нескольких группах. "
                "Передай математическое выражение в expression."
            ),
            "parameters": CalculateInput.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_text",
            "description": (
                "Подсчитывает количественные характеристики переданного текста: "
                "число слов, символов, предложений и строк. "
                "Используй, если пользователь просит посчитать эти показатели "
                "или выполнить количественный анализ текста. "
                "Не используй для смыслового анализа, пересказа, "
                "определения темы или поиска ошибок в тексте."
            ),
            "parameters": AnalyzeTextInput.model_json_schema(),
        },
    },
]


# Выполнение выбранного инструмента

def execute_tool(
    name: str,
    arguments: str,
    retriever: Any = None,
) -> dict:
    try:
        args = json.loads(arguments)

        if name == "calculate":
            data = CalculateInput.model_validate(args)
            result = CalculateOutput(
                expression=data.expression,
                result=safe_calculate(data.expression),
            )

        elif name == "analyze_text":
            data = AnalyzeTextInput.model_validate(args)
            result = analyze_text(data.text)

        elif name == "search_knowledge":
            if retriever is None:
                raise ValueError("Поиск по базе знаний недоступен")

            data = SearchKnowledgeInput.model_validate(args)
            chunks = retriever.search(data.query, top_k=data.top_k)

            result = SearchKnowledgeOutput(
                results=[
                    SearchResult(
                        text=chunk.text,
                        source=chunk.source,
                        score=chunk.score,
                    )
                    for chunk in chunks
                ]
            )

        else:
            raise ValueError(f"Неизвестный инструмент: {name}")

        return result.model_dump()

    except (ValueError, TypeError, ZeroDivisionError, ArithmeticError) as exc:
        return {"error": str(exc)}
    except Exception:
        return {"error": "Не удалось выполнить инструмент"}
