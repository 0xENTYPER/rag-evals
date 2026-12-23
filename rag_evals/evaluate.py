"""Retrieval evaluation: for each labelled question, where did the right chunk land?

A question is labelled with the document it is answered in and a short piece of evidence text.
Every chunk of that document that contains the evidence is a correct answer ("gold"). Labelling by
evidence instead of by chunk id means the labels survive a change of chunk size.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

from .corpus import Chunk
from .rerank import Reranker
from .retrieve import Retriever

KS = (1, 3, 5, 10)


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    doc: str
    evidence: str


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).lower()


def load_questions(path: str | Path) -> list[Question]:
    return [Question(**json.loads(line)) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def gold_chunks(question: Question, chunks: Sequence[Chunk]) -> set[int]:
    evidence = _norm(question.evidence)
    return {i for i, c in enumerate(chunks) if c.doc == question.doc and evidence in _norm(c.text)}


@dataclass
class Row:
    id: str
    question: str
    rank: int | None                 # 1-based position of the first gold chunk; None if outside the list
    first_stage_rank: int | None     # the same, before reranking
    top: list[str] = field(default_factory=list)


@dataclass
class Report:
    retriever: str
    reranker: str
    candidates: int
    questions: int
    hit: dict[str, float]
    mrr: float
    ndcg: float
    candidate_recall: float          # share of questions whose gold chunk made it into the candidate list at all
    rows: list[Row]

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("rows")
        return d


def first_gold(ranked: Sequence[int], gold: set[int]) -> int | None:
    return next((pos + 1 for pos, idx in enumerate(ranked) if idx in gold), None)


def ndcg_at(ranked: Sequence[int], gold: set[int], k: int = 10) -> float:
    """Binary relevance. Overlapping chunks can both be gold, so the ideal ranking has min(k, |gold|) hits."""
    dcg = sum(1 / math.log2(pos + 2) for pos, idx in enumerate(ranked[:k]) if idx in gold)
    ideal = sum(1 / math.log2(pos + 2) for pos in range(min(k, len(gold))))
    return dcg / ideal if ideal else 0.0


def evaluate(
    chunks: Sequence[Chunk],
    questions: Sequence[Question],
    retriever: Retriever,
    reranker: Reranker | None = None,
    candidates: int = 30,
    on_row=None,
) -> Report:
    rows: list[Row] = []
    ndcgs: list[float] = []
    in_candidates = 0
    for q in questions:
        gold = gold_chunks(q, chunks)
        if not gold:
            raise ValueError(f"{q.id}: no chunk of {q.doc} contains the evidence text; fix the label or the chunking")
        ranked = retriever.search(q.question, candidates)
        first = first_gold(ranked, gold)
        in_candidates += first is not None
        if reranker is not None:
            order = reranker.rerank(q.question, [chunks[i].indexed_text for i in ranked])
            ranked = [ranked[i] for i in order]
        rank = first_gold(ranked, gold)
        ndcgs.append(ndcg_at(ranked, gold))
        row = Row(q.id, q.question, rank, first, [chunks[i].id for i in ranked[:5]])
        rows.append(row)
        if on_row:
            on_row(row)
    n = len(rows)
    return Report(
        retriever=retriever.name,
        reranker=reranker.name if reranker else "none",
        candidates=candidates,
        questions=n,
        hit={str(k): sum(1 for r in rows if r.rank and r.rank <= k) / n for k in KS},
        mrr=sum(1 / r.rank for r in rows if r.rank and r.rank <= 10) / n,
        ndcg=sum(ndcgs) / n,
        candidate_recall=in_candidates / n,
        rows=rows,
    )


def save(report: Report, folder: str | Path) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{report.retriever}__{report.reranker}.json".replace("+", "-")
    path.write_text(json.dumps(asdict(report), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def table(folder: str | Path) -> str:
    """Markdown table of every saved run, best hit@5 first. The README table is generated from this."""
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(folder).glob("*.json"))]
    reports.sort(key=lambda r: (-r["hit"]["5"], -r["mrr"], r["retriever"], r["reranker"]))
    lines = [
        "| retriever | reranker | hit@1 | hit@3 | hit@5 | hit@10 | MRR@10 | nDCG@10 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in reports:
        h = r["hit"]
        lines.append(
            f"| {r['retriever']} | {r['reranker']} | {h['1']:.3f} | {h['3']:.3f} | {h['5']:.3f} | {h['10']:.3f} "
            f"| {r['mrr']:.3f} | {r['ndcg']:.3f} |"
        )
    return "\n".join(lines)
