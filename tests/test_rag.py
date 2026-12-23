"""Everything here runs offline: the model is replaced by a function."""
import json
from pathlib import Path

import pytest

from rag_evals import evaluate as ev
from rag_evals import retrieve
from rag_evals.answer import answer
from rag_evals.corpus import Chunk, chunk_text, load_corpus, parse_rst
from rag_evals.rerank import ClaudeReranker, complete_order

ROOT = Path(__file__).resolve().parent.parent


class FakeLLM:
    def __init__(self, fn):
        self.fn, self.calls = fn, []

    def call_tool(self, system, user, tool, max_tokens=8000):
        self.calls.append((system, user, tool["name"]))
        return self.fn(user)


@pytest.fixture(scope="module")
def corpus():
    return load_corpus(ROOT / "data" / "peps")


@pytest.fixture(scope="module")
def questions():
    return ev.load_questions(ROOT / "data" / "questions.jsonl")


def test_parse_rst_tracks_nested_sections():
    raw = "PEP: 1\nTitle: Demo\n\nIntro\n=====\n\nalpha\n\nDetail\n------\n\nbeta\n\nNext\n====\n\ngamma\n"
    fields, sections = parse_rst(raw)
    assert fields == {"PEP": "1", "Title": "Demo"}
    assert sections == [(["Intro"], "alpha"), (["Intro", "Detail"], "beta"), (["Next"], "gamma")]


def test_chunks_respect_the_word_limit_and_overlap():
    text = "\n\n".join(" ".join(f"p{p}w{w}" for w in range(50)) for p in range(6))
    chunks = chunk_text(text, max_words=120, overlap=20)
    assert all(len(c.split()) <= 120 for c in chunks)
    assert "p5w49" in chunks[-1] and "p0w0" in chunks[0]
    assert set(chunks[0].split()[-20:]) & set(chunks[1].split())          # neighbours share the overlap


def test_long_paragraph_is_split_without_losing_words():
    words = [f"w{i}" for i in range(500)]
    chunks = chunk_text(" ".join(words), max_words=100, overlap=10)
    assert {w for c in chunks for w in c.split()} == set(words)
    assert all(len(c.split()) <= 100 for c in chunks)


def test_corpus_loads_and_ids_are_unique(corpus):
    assert len({c.doc for c in corpus}) == 60
    assert len({c.id for c in corpus}) == len(corpus)
    assert all(c.title.startswith("PEP ") and c.text for c in corpus)
    assert not any(c.section.lower().endswith("copyright") for c in corpus)


def test_every_question_has_a_gold_chunk(corpus, questions):
    ids = [q.id for q in questions]
    assert len(ids) == len(set(ids))
    for q in questions:
        assert ev.gold_chunks(q, corpus), q.id


def test_labels_survive_rechunking(questions):
    small = load_corpus(ROOT / "data" / "peps", max_words=90, overlap=30)
    missing = [q.id for q in questions if not ev.gold_chunks(q, small)]
    assert not missing


def test_bm25_ranks_the_exact_wording_first():
    texts = ["the cat sat on the mat", "walrus operator assignment expressions", "dogs chase cats in the park"]
    bm25 = retrieve.BM25(texts)
    assert bm25.search("walrus assignment", 3)[0] == 1
    assert bm25.search("zzz unknown words", 2) == [0, 1]                  # no match: stable order, no crash


def test_hybrid_prefers_what_both_retrievers_agree_on():
    class Fixed:
        def __init__(self, name, order):
            self.name, self.order = name, order

        def search(self, query, k):
            return self.order[:k]

    fused = retrieve.Hybrid([Fixed("a", [3, 1, 2]), Fixed("b", [1, 9, 3])]).search("q", 3)
    assert fused[:2] == [1, 3] and fused[2] in (2, 9)


def test_unknown_retriever_is_a_clear_error():
    with pytest.raises(ValueError, match="unknown retriever"):
        retrieve.build("faiss", ["a"])


@pytest.mark.parametrize(
    "order,expected",
    [([2, 0], [2, 0, 1]), ([], [0, 1, 2]), ([5, -1, 1, 1, "x", True], [1, 0, 2]), ([0, 1, 2], [0, 1, 2])],
)
def test_complete_order_is_always_a_permutation(order, expected):
    assert complete_order(order, 3) == expected


def test_metrics_on_a_hand_made_case():
    assert ev.first_gold([7, 4, 9], {9}) == 3
    assert ev.first_gold([7, 4], {9}) is None
    assert ev.ndcg_at([9, 1, 2], {9}) == 1.0
    assert 0 < ev.ndcg_at([1, 9, 2], {9}) < 1
    assert ev.ndcg_at([1, 2], {9}) == 0.0


def test_claude_reranker_sends_numbered_passages_and_applies_the_order():
    llm = FakeLLM(lambda user: {"order": [3, 1]})
    order = ClaudeReranker(llm).rerank("q", ["alpha", "beta", "gamma"])
    assert order == [2, 0, 1]
    assert "[1] alpha" in llm.calls[0][1] and "[3] gamma" in llm.calls[0][1] and llm.calls[0][2] == "rank"


def test_a_perfect_reranker_lifts_hit_at_1_to_candidate_recall(corpus, questions):
    """The reranker can only promote what the retriever found: its ceiling is candidate recall."""
    retriever = retrieve.BM25([c.indexed_text for c in corpus])
    base = ev.evaluate(corpus, questions, retriever)
    by_text = {c.indexed_text: i for i, c in enumerate(corpus)}

    class Oracle:
        name = "oracle"

        def rerank(self, query, passages):
            q = next(q for q in questions if q.question == query)
            gold = ev.gold_chunks(q, corpus)
            return sorted(range(len(passages)), key=lambda i: by_text[passages[i]] not in gold)

    best = ev.evaluate(corpus, questions, retriever, Oracle())
    assert best.hit["1"] == pytest.approx(base.candidate_recall)
    assert best.hit["1"] > base.hit["1"]
    assert best.candidate_recall == base.candidate_recall


def test_a_garbage_reranker_cannot_lose_candidates(corpus, questions):
    retriever = retrieve.BM25([c.indexed_text for c in corpus])
    report = ev.evaluate(corpus, questions[:10], retriever, ClaudeReranker(FakeLLM(lambda u: {"order": "nonsense"})))
    assert all(len(r.top) == 5 for r in report.rows)
    assert report.hit["10"] <= report.candidate_recall


def test_saved_report_round_trips_into_the_table(tmp_path, corpus, questions):
    report = ev.evaluate(corpus, questions[:5], retrieve.BM25([c.indexed_text for c in corpus]))
    path = ev.save(report, tmp_path)
    assert json.loads(path.read_text())["questions"] == 5
    assert "| bm25 | none |" in ev.table(tmp_path)


def test_answer_keeps_only_citations_that_were_in_the_context():
    chunks = [Chunk("d#0", "d", "Doc", "S", "walrus operator explained"), Chunk("d#1", "d", "Doc", "S", "unrelated text here")]
    retriever = retrieve.BM25([c.indexed_text for c in chunks])
    llm = FakeLLM(lambda user: {"answerable": True, "answer": "It is :=.", "citations": ["d#0", "made-up#9"]})
    result = answer("walrus operator", chunks, retriever, llm, k=2)
    assert result.answerable and result.citations == ["d#0"] and result.dropped == ["made-up#9"]
    assert "[d#0]" in llm.calls[0][1]


def test_answer_without_a_real_citation_is_not_answerable():
    chunks = [Chunk("d#0", "d", "Doc", "S", "walrus operator explained")]
    llm = FakeLLM(lambda user: {"answerable": True, "answer": "Trust me.", "citations": ["elsewhere#1"]})
    result = answer("walrus", chunks, retrieve.BM25([c.indexed_text for c in chunks]), llm, k=1)
    assert not result.answerable and result.text == ""
