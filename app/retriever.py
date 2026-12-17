
import re
from dataclasses import dataclass
from pathlib import Path

import pymorphy3
from rank_bm25 import BM25Okapi


@dataclass
class RetrievedChunk:
    text: str
    source: str
    score: float


class BM25Retriever:
    def __init__(self, knowledge_dir: str = "knowledge_base"):
        self.knowledge_dir = Path(knowledge_dir)
        self.chunks: list[RetrievedChunk] = []
        self.bm25 = None
        self.morph = pymorphy3.MorphAnalyzer()

        self._load_documents()

    def _tokenize(self, text: str) -> list[str]:
        words = re.findall(r"[a-zа-яё0-9]+", text.lower())

        normalized_words = []

        for word in words:
            if re.fullmatch(r"[а-яё]+", word):
                word = self.morph.parse(word)[0].normal_form

            normalized_words.append(word)

        return normalized_words

    def _expand_query(self, query: str) -> str:
        expansions = {
            "микросервис": [
                "независимое масштабирование",
                "независимое развертывание",
                "инфраструктура",
            ],
            "mongodb": [
                "документная база данных",
                "гибкая структура",
                "вложенные объекты",
            ],
            "документный": [
                "изменение структуры",
                "вложенные данные",
                "гибкая схема",
            ],
            "сопровождение": [
                "модульная архитектура",
                "самостоятельные компоненты",
                "границы модулей",
            ],
        }

        words = self._tokenize(query)
        expanded_terms = []

        for word in words:
            for keyword, related_terms in expansions.items():
                keyword_normalized = self._tokenize(keyword)

                if word in keyword_normalized:
                    expanded_terms.extend(related_terms)

        return query + " " + " ".join(expanded_terms)

    def _split_into_chunks(
        self, text: str, source: str
    ) -> list[RetrievedChunk]:
        sections = re.split(r"(?m)(?=^#{1,3}\s)", text)

        chunks = []

        for section in sections:
            section = section.strip()

            if not section:
                continue

            if len(section) < 40:
                continue

            chunks.append(
                RetrievedChunk(
                    text=section,
                    source=source,
                    score=0.0,
                )
            )

        return chunks

    def _load_documents(self) -> None:
        files = list(self.knowledge_dir.rglob("*.md"))

        for file_path in files:
            text = file_path.read_text(encoding="utf-8")

            relative_path = str(file_path.relative_to(self.knowledge_dir))

            self.chunks.extend(
                self._split_into_chunks(text, relative_path)
            )

        if self.chunks:
            tokenized_chunks = [
                self._tokenize(chunk.text)
                for chunk in self.chunks
            ]

            self.bm25 = BM25Okapi(tokenized_chunks)

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        if not self.chunks or self.bm25 is None:
            return []

        expanded_query = self._expand_query(query)
        query_tokens = self._tokenize(expanded_query)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )

        results = []

        for index in ranked_indices[:top_k]:
            score = float(scores[index])

            if score <= 0:
                continue

            chunk = self.chunks[index]

            results.append(
                RetrievedChunk(
                    text=chunk.text,
                    source=chunk.source,
                    score=round(score, 4),
                )
            )

        return results
