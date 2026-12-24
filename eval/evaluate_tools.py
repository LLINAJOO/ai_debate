
"""Оценка выбора и использования инструментов AI Debate Lab."""

import argparse
import asyncio
import csv
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

import httpx

from app.tools import (
    SearchKnowledgeInput,
    CalculateInput,
    AnalyzeTextInput,
)

RESULTS_DIR = Path("eval/tools_results")


def load_dataset(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    required = {"id", "category", "task", "expected_tool"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"В CSV должны быть столбцы: {required}")

    return rows


async def run_one(client: httpx.AsyncClient, row: dict) -> dict:
    started = time.perf_counter()

    record = {
        "id": row["id"],
        "category": row["category"],
        "task": row["task"],
        "expected_tool": row["expected_tool"].strip(),
        "ok": False,
        "error": None,
        "response": None,
        "wall_seconds": None,
    }

    try:
        response = await client.post(
            "/debate",
            json={
                "task": row["task"],
                "rounds": 1,
                "temperature": 0.0,
                "use_tools": True,
            },
        )

        if response.status_code == 200:
            record["ok"] = True
            record["response"] = response.json()
        else:
            record["error"] = response.text[:1000]

    except httpx.HTTPError as error:
        record["error"] = f"{type(error).__name__}: {error}"

    record["wall_seconds"] = round(time.perf_counter() - started, 3)
    return record

def validate_tool_arguments(call: dict) -> bool:
    """Проверяет аргументы вызова инструмента через Pydantic."""

    models = {
        "search_knowledge": SearchKnowledgeInput,
        "calculate": CalculateInput,
        "analyze_text": AnalyzeTextInput,
    }

    model = models.get(call.get("name"))

    if model is None:
        return False

    try:
        model.model_validate_json(call.get("arguments", "{}"))
        return True
    except Exception:
        return False

def evaluate(records: list[dict]) -> dict:
    successful = [r for r in records if r["ok"]]

    selection_correct = 0
    execution_success = 0
    total_calls = 0
    unnecessary_calls = 0
    valid_arguments = 0
    no_tool_tasks = 0
    task_success = 0
    latencies = []

    for record in records:
        if not record["ok"]:
            continue

        response = record["response"]
        calls = response.get("tool_calls", [])

        expected = record["expected_tool"]
        actual = sorted({call["name"] for call in calls})

        expected_list = [expected] if expected else []

        if actual == expected_list:
            selection_correct += 1

        if not expected:
            no_tool_tasks += 1
            if calls:
                unnecessary_calls += 1

        for call in calls:
            total_calls += 1

            if validate_tool_arguments(call):
                valid_arguments += 1

            result = call.get("result")

            if isinstance(result, dict) and "error" not in result:
                execution_success += 1

        if expected and actual == expected_list and calls:
            if all(
                isinstance(call.get("result"), dict)
                and "error" not in call["result"]
                for call in calls
            ):
                task_success += 1

        elif not expected and not calls:
            task_success += 1

        latency = response.get("latency_seconds")
        if latency is not None:
            latencies.append(latency)

    count = len(successful)

    return {
        "tasks_total": len(records),
        "tasks_successful_api": count,
        "tool_selection_accuracy_percent": round(
            100 * selection_correct / count, 1
        ) if count else 0,
        "tool_execution_success_rate_percent": round(
            100 * execution_success / total_calls, 1
        ) if total_calls else None,
        "unnecessary_tool_call_rate_percent": round(
            100 * unnecessary_calls / no_tool_tasks, 1
        ) if no_tool_tasks else None,
        "task_success_rate_percent": round(
            100 * task_success / count, 1
        ) if count else 0,
        "total_tool_calls": total_calls,
        "argument_validity_rate_percent": round(
            100 * valid_arguments / total_calls, 1
        ) if total_calls else None,
        "valid_tool_arguments": valid_arguments,
        "average_latency_seconds": round(
            statistics.mean(latencies), 2
        ) if latencies else None,
    }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default="eval/tools_dataset.csv",
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
    )
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    dataset = load_dataset(Path(args.dataset))

    if args.limit:
        dataset = dataset[:args.limit]

    async with httpx.AsyncClient(
        base_url=args.base_url,
        timeout=900,
    ) as client:
        health_response = await client.get("/health")
        health = health_response.json()

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = RESULTS_DIR / f"tools_{stamp}"
        run_dir.mkdir(parents=True, exist_ok=True)

        config = {
            "started": stamp,
            "model": health.get("model"),
            "temperature": 0.0,
            "rounds": 1,
            "use_tools": True,
            "dataset": args.dataset,
            "tasks": len(dataset),
        }

        (run_dir / "config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        records = []

        raw_path = run_dir / "results.jsonl"

        for index, row in enumerate(dataset, start=1):
            record = await run_one(client, row)
            records.append(record)

            with open(raw_path, "a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")

            status = "OK" if record["ok"] else "ERROR"
            print(
                f"[{index}/{len(dataset)}] {status} "
                f"{row['id']} — {record['wall_seconds']} сек"
            )

        metrics = evaluate(records)

        (run_dir / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print("\n=== Результаты оценки инструментов ===")
        for name, value in metrics.items():
            print(f"{name}: {value}")

        print(f"\nРезультаты сохранены в: {run_dir}")


if __name__ == "__main__":
    asyncio.run(main())
