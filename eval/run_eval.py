"""Прогон проверочного набора через API AI Debate Lab.

Команды:
  python eval/run_eval.py run --label baseline
  python eval/run_eval.py compare eval/runs/<прогон_A> eval/runs/<прогон_B>
"""
import argparse
import asyncio
import csv
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

RUNS_DIR = Path("eval/runs")


# ---------- Набор данных ----------

def load_dataset(path: Path) -> list[dict]:
    """CSV со столбцами id, category, task (category необязателен)."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f)]
    if not rows or "id" not in rows[0] or "task" not in rows[0]:
        sys.exit(f"В {path} должны быть столбцы id и task")
    clean, seen = [], set()
    for r in rows:
        rid, task = (r.get("id") or "").strip(), (r.get("task") or "").strip()
        if not rid or not task:
            continue
        if rid in seen:
            sys.exit(f"Повторяющийся id в наборе данных: {rid}")
        seen.add(rid)
        clean.append({"id": rid, "category": (r.get("category") or "").strip(), "task": task})
    if not clean:
        sys.exit("Набор данных пуст")
    return clean


# ---------- Запросы к API ----------

async def run_one(client: httpx.AsyncClient, row: dict, rounds: int, temperature: float,
                  prompt_version: str | None = None, judge_mode: str = "plain") -> dict:
    rec = {"id": row["id"], "category": row["category"], "task": row["task"],
           "ok": False, "http_status": None, "error": None,
           "wall_seconds": None, "response": None}
    started = time.perf_counter()
    try:
        body = {"task": row["task"], "rounds": rounds, "temperature": temperature}
        if prompt_version:
            body["prompt_version"] = prompt_version
        if judge_mode != "plain":
            body["judge_mode"] = judge_mode
        r = await client.post("/debate", json=body)
        rec["http_status"] = r.status_code
        if r.status_code == 200:
            rec["ok"], rec["response"] = True, r.json()
        else:
            try:
                rec["error"] = str(r.json().get("detail", r.text))
            except Exception:
                rec["error"] = r.text[:500]
    except httpx.HTTPError as e:
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["wall_seconds"] = round(time.perf_counter() - started, 3)
    return rec


async def run_all(client, dataset, rounds, temperature, concurrency, raw_path: Path,
                  prompt_version: str | None = None, judge_mode: str = "plain") -> list[dict]:
    sem = asyncio.Semaphore(concurrency)
    done = 0
    total = len(dataset)

    async def worker(row):
        nonlocal done
        async with sem:
            rec = await run_one(client, row, rounds, temperature, prompt_version, judge_mode)
        done += 1
        mark = "ok " if rec["ok"] else "ERR"
        print(f"[{done}/{total}] {mark} {rec['id']}  {rec['wall_seconds']} с"
              + ("" if rec["ok"] else f"  — {rec['error']}"), flush=True)
        with open(raw_path, "a", encoding="utf-8") as f:   # пишем сразу: ничего не теряется при обрыве
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    results = await asyncio.gather(*(worker(r) for r in dataset))
    return list(results)


# ---------- Сводка ----------

def _final_decision(rec: dict) -> str:
    if not rec.get("ok"):
        return ""
    return rec["response"]["final_report"]["final_decision"]


def write_summary(records: list[dict], path: Path) -> None:
    cols = ["id", "категория", "запрос", "результат", "статус", "задержка_сек",
            "токены", "вызовы_llm", "ошибка"]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in records:
            resp = r.get("response") or {}
            w.writerow([
                r["id"], r["category"], r["task"], _final_decision(r),
                "ok" if r["ok"] else f"ошибка {r['http_status'] or ''}".strip(),
                resp.get("latency_seconds", ""),
                (resp.get("usage") or {}).get("total_tokens", ""),
                resp.get("llm_calls", ""),
                r["error"] or "",
            ])


def _p95(values: list[float]) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))]


def stats(records: list[dict]) -> dict:
    ok = [r for r in records if r["ok"]]
    lat = [r["response"]["latency_seconds"] for r in ok]
    tok = [r["response"]["usage"]["total_tokens"] for r in ok
           if r["response"]["usage"].get("total_tokens") is not None]
    return {
        "задач": len(records),
        "успешно": len(ok),
        "доля_успешных_%": round(100 * len(ok) / len(records), 1) if records else 0,
        "задержка_медиана_сек": round(statistics.median(lat), 1) if lat else None,
        "задержка_p95_сек": round(_p95(lat), 1) if lat else None,
        "токены_среднее": round(statistics.mean(tok)) if tok else None,
    }


def print_stats(title: str, st: dict) -> None:
    print(f"\n== {title} ==")
    for k, v in st.items():
        print(f"  {k}: {v}")


# ---------- Команды ----------

async def cmd_run(args) -> None:
    dataset = load_dataset(Path(args.dataset))
    if args.limit:
        dataset = dataset[: args.limit]

    async with httpx.AsyncClient(base_url=args.base_url, timeout=args.timeout) as client:
        await execute(client, dataset, args)


async def execute(client, dataset, args) -> Path:
    try:
        health = (await client.get("/health")).json()
    except Exception as e:
        sys.exit(f"Приложение недоступно по адресу {args.base_url} ({e}).\n"
                 "Запустите его командой: uvicorn app.main:app")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS_DIR / f"{args.label}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {"label": args.label, "started": stamp, "model": health.get("model"),
              "rounds": args.rounds, "temperature": args.temperature,
              "dataset": str(args.dataset), "tasks": len(dataset),
              "concurrency": args.concurrency,
              "prompt_version": getattr(args, "prompt_version", None),
              "judge_mode": getattr(args, "judge_mode", "plain")}
    (run_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    print(f"Прогон: {run_dir}\nМодель: {config['model']}, промпт: {config['prompt_version'] or 'текущий'}, раундов: {args.rounds}, "
          f"температура: {args.temperature}, задач: {len(dataset)}\n")

    raw_path = run_dir / "results.jsonl"
    records = await run_all(client, dataset, args.rounds, args.temperature,
                            args.concurrency, raw_path, getattr(args, "prompt_version", None),
                            getattr(args, "judge_mode", "plain"))
    write_summary(records, run_dir / "summary.csv")
    print_stats("Итог прогона", stats(records))
    print(f"\nСводная таблица: {run_dir / 'summary.csv'}"
          f"\nПолные ответы:   {raw_path}")
    return run_dir


def load_run(run_dir: Path) -> tuple[dict, list[dict]]:
    raw = run_dir / "results.jsonl"
    if not raw.exists():
        sys.exit(f"Нет файла {raw}")
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    records = [json.loads(l) for l in raw.read_text(encoding="utf-8").splitlines() if l.strip()]
    return config, records


def cmd_compare(args) -> None:
    a_dir, b_dir = Path(args.run_a), Path(args.run_b)
    cfg_a, rec_a = load_run(a_dir)
    cfg_b, rec_b = load_run(b_dir)
    by_a, by_b = {r["id"]: r for r in rec_a}, {r["id"]: r for r in rec_b}
    ids = [i for i in by_a if i in by_b]
    if not ids:
        sys.exit("В прогонах нет общих задач (id не пересекаются)")

    def cell(r, key):
        resp = r.get("response") or {}
        return {"lat": resp.get("latency_seconds", ""),
                "tok": (resp.get("usage") or {}).get("total_tokens", "")}[key]

    out = Path(args.out) if args.out else RUNS_DIR / f"compare_{a_dir.name}_vs_{b_dir.name}.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "запрос", "результат_A", "результат_B", "статус_A", "статус_B",
                    "задержка_A", "задержка_B", "токены_A", "токены_B"])
        for i in ids:
            a, b = by_a[i], by_b[i]
            w.writerow([i, a["task"], _final_decision(a), _final_decision(b),
                        "ok" if a["ok"] else "ошибка", "ok" if b["ok"] else "ошибка",
                        cell(a, "lat"), cell(b, "lat"), cell(a, "tok"), cell(b, "tok")])

    for name, cfg, recs in (("A", cfg_a, [by_a[i] for i in ids]), ("B", cfg_b, [by_b[i] for i in ids])):
        print_stats(f"{name}: {cfg['label']} (модель {cfg['model']}, раундов {cfg['rounds']}, "
                    f"температура {cfg['temperature']})", stats(recs))
    print(f"\nСравнение по задачам: {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="прогнать набор данных через API")
    r.add_argument("--dataset", default="eval/dataset.csv")
    r.add_argument("--label", default="run", help="метка эксперимента, например baseline")
    r.add_argument("--base-url", default="http://127.0.0.1:8000")
    r.add_argument("--rounds", type=int, default=1, choices=[1, 2, 3])
    r.add_argument("--temperature", type=float, default=0.3)
    r.add_argument("--concurrency", type=int, default=1,
                   help="сколько задач одновременно (для Ollama оставьте 1)")
    r.add_argument("--timeout", type=float, default=900, help="таймаут одной задачи, сек")
    r.add_argument("--judge-mode", default="plain", choices=["plain", "sgr"],
                   help="режим Судьи: plain (обычный) или sgr (Schema-Guided Reasoning)")
    r.add_argument("--prompt-version", default=None,
                   choices=[f"v{i}" for i in range(9)],
                   help="версия промпта (app/prompts.py); без параметра — текущие промпты")
    r.add_argument("--limit", type=int, default=0, help="взять только первые N задач (проверка)")

    c = sub.add_parser("compare", help="сравнить два прогона")
    c.add_argument("run_a")
    c.add_argument("run_b")
    c.add_argument("--out", default="")

    args = p.parse_args()
    if args.cmd == "run":
        asyncio.run(cmd_run(args))
    else:
        cmd_compare(args)


if __name__ == "__main__":
    main()
