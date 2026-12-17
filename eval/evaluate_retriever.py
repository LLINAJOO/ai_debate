import csv
import json
import math
import re
import sys
from pathlib import Path
from statistics import mean

# Добавляем корень проекта в путь импорта.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.retriever import BM25Retriever


DATASET_PATH = ROOT / "eval" / "retrieval_dataset.csv"
QRELS_PATH = ROOT / "eval" / "retrieval_qrels.csv"
RESULTS_DIR = ROOT / "eval" / "retrieval_results"

K = 3

# Сопоставляем заголовки фрагментов с их ID.
CHUNK_IDS = {
    ("software_architecture.md", "Монолитная архитектура"): "arch01",
    ("software_architecture.md", "Микросервисная архитектура"): "arch02",
    ("software_architecture.md", "Модульная архитектура"): "arch03",
    ("software_architecture.md", "Критерии выбора архитектуры"): "arch04",
    ("databases.md", "Реляционные базы данных"): "db01",
    ("databases.md", "Документные базы данных"): "db02",
    ("databases.md", "Критерии выбора базы данных"): "db03",
    ("databases.md", "Подход к выбору"): "db04",
}


def get_chunk_id(chunk):
    match = re.search(r"(?m)^##\s+\d+\.\s+(.+)$", chunk.text)

    if not match:
        raise ValueError(
            f"Не удалось определить заголовок фрагмента: {chunk.source}"
        )

    heading = match.group(1).strip()
    key = (Path(chunk.source).name, heading)

    if key not in CHUNK_IDS:
        raise ValueError(f"Неизвестный фрагмент: {key}")

    return CHUNK_IDS[key]


def load_dataset():
    with DATASET_PATH.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def load_qrels():
    qrels = {}

    with QRELS_PATH.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            query_id = row["query_id"]
            chunk_id = row["chunk_id"]
            relevance = int(row["relevance"])

            if relevance not in (0, 1, 2):
                raise ValueError(f"Недопустимая релевантность: {relevance}")

            qrels.setdefault(query_id, {})[chunk_id] = relevance

    return qrels


def precision_at_k(ranked, relevant, k):
    hits = sum(
        1 for chunk_id in ranked[:k]
        if relevant.get(chunk_id, 0) > 0
    )
    return hits / k


def recall_at_k(ranked, relevant, k):
    total_relevant = sum(
        1 for value in relevant.values()
        if value > 0
    )

    if total_relevant == 0:
        return 0.0

    hits = sum(
        1 for chunk_id in ranked[:k]
        if relevant.get(chunk_id, 0) > 0
    )

    return hits / total_relevant


def mrr_at_k(ranked, relevant, k):
    for rank, chunk_id in enumerate(ranked[:k], start=1):
        if relevant.get(chunk_id, 0) > 0:
            return 1 / rank

    return 0.0


def map_at_k(ranked, relevant, k):
    total_relevant = sum(
        1 for value in relevant.values()
        if value > 0
    )

    if total_relevant == 0:
        return 0.0

    hits = 0
    precision_sum = 0.0

    for rank, chunk_id in enumerate(ranked[:k], start=1):
        if relevant.get(chunk_id, 0) > 0:
            hits += 1
            precision_sum += hits / rank

    return precision_sum / total_relevant


def dcg_at_k(ranked, relevant, k):
    score = 0.0

    for rank, chunk_id in enumerate(ranked[:k], start=1):
        relevance = relevant.get(chunk_id, 0)
        gain = (2 ** relevance) - 1
        score += gain / math.log2(rank + 1)

    return score


def ndcg_at_k(ranked, relevant, k):
    actual_dcg = dcg_at_k(ranked, relevant, k)

    ideal_relevances = sorted(
        relevant.values(),
        reverse=True,
    )[:k]

    ideal_dcg = 0.0

    for rank, relevance in enumerate(ideal_relevances, start=1):
        gain = (2 ** relevance) - 1
        ideal_dcg += gain / math.log2(rank + 1)

    if ideal_dcg == 0:
        return 0.0

    return actual_dcg / ideal_dcg


def main():
    dataset = load_dataset()
    qrels = load_qrels()

    retriever = BM25Retriever(
        knowledge_dir=str(ROOT / "eval" / "retrieval_corpus")
    )

    if not retriever.chunks:
        raise RuntimeError("База знаний пуста.")

    # Проверяем, что все фрагменты имеют известные ID.
    indexed_chunks = {
        get_chunk_id(chunk)
        for chunk in retriever.chunks
    }

    if indexed_chunks != set(CHUNK_IDS.values()):
        raise RuntimeError(
            f"Набор фрагментов не совпадает с ожидаемым: {indexed_chunks}"
        )

    query_ids = {row["query_id"] for row in dataset}

    if query_ids != set(qrels):
        raise RuntimeError("Вопросы и qrels не совпадают по ID.")

    per_query = []

    for row in dataset:
        query_id = row["query_id"]
        query = row["query"]

        relevant = qrels[query_id]

        # Получаем полное ранжирование, чтобы вычислить метрики.
        retrieved = retriever.search(
            query,
            top_k=len(retriever.chunks),
        )

        ranked_ids = [get_chunk_id(chunk) for chunk in retrieved]

        metrics = {
            "precision_at_1": precision_at_k(ranked_ids, relevant, 1),
            "precision_at_3": precision_at_k(ranked_ids, relevant, K),
            "recall_at_3": recall_at_k(ranked_ids, relevant, K),
            "mrr_at_3": mrr_at_k(ranked_ids, relevant, K),
            "map_at_3": map_at_k(ranked_ids, relevant, K),
            "ndcg_at_3": ndcg_at_k(ranked_ids, relevant, K),
        }

        per_query.append({
            "query_id": query_id,
            "query": query,
            "retrieved_chunks": ranked_ids,
            "relevant_chunks": [
                chunk_id
                for chunk_id, value in relevant.items()
                if value > 0
            ],
            **metrics,
        })

    metric_names = [
        "precision_at_1",
        "precision_at_3",
        "recall_at_3",
        "mrr_at_3",
        "map_at_3",
        "ndcg_at_3",
    ]

    summary = {
        metric: round(
            mean(row[metric] for row in per_query),
            4,
        )
        for metric in metric_names
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    result = {
        "retriever": "BM25",
        "queries_count": len(dataset),
        "chunks_count": len(retriever.chunks),
        "k": K,
        "metrics": summary,
    }

    with (RESULTS_DIR / "best_metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(result, file, ensure_ascii=False, indent=4)

    with (RESULTS_DIR / "best_per_query.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        fieldnames = list(per_query[0].keys())
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for row in per_query:
            output_row = row.copy()
            output_row["retrieved_chunks"] = ";".join(
                output_row["retrieved_chunks"]
            )
            output_row["relevant_chunks"] = ";".join(
                output_row["relevant_chunks"]
            )
            writer.writerow(output_row)

    print("\nРезультаты оценки BM25")
    print("-" * 40)

    for metric, value in summary.items():
        print(f"{metric}: {value:.4f}")

    print("\nКоличество вопросов:", len(dataset))
    print("Количество фрагментов:", len(retriever.chunks))
    print("Результаты сохранены в:", RESULTS_DIR)


if __name__ == "__main__":
    main()
