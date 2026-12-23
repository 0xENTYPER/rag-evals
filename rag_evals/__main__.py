"""Command line: python -m rag_evals {search,eval,misses,report,ask}"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from . import evaluate as ev
from . import rerank, retrieve
from .corpus import load_corpus

ROOT = Path(__file__).resolve().parent.parent
BEGIN, END = "<!-- results:begin -->", "<!-- results:end -->"


def _corpus(args):
    chunks = load_corpus(args.corpus, args.chunk_words, args.overlap)
    return chunks, [c.indexed_text for c in chunks]


def cmd_search(args) -> int:
    chunks, texts = _corpus(args)
    for rank, i in enumerate(retrieve.build(args.retriever, texts).search(args.query, args.k), 1):
        c = chunks[i]
        print(f"{rank:>2}. {c.id}  {c.title} | {c.section}\n    {' '.join(c.text.split())[:200]}")
    return 0


def cmd_eval(args) -> int:
    chunks, texts = _corpus(args)
    questions = ev.load_questions(args.questions)
    retriever = retrieve.build(args.retriever, texts)
    reranker = rerank.build(args.rerank)
    done = [0]

    def progress(row):
        done[0] += 1
        print(f"\r{done[0]}/{len(questions)}", end="", file=sys.stderr, flush=True)

    report = ev.evaluate(chunks, questions, retriever, reranker, args.candidates, progress if reranker else None)
    path = ev.save(report, args.results)
    print(file=sys.stderr)
    print(json.dumps(report.summary(), indent=1))
    print(f"saved {path}", file=sys.stderr)
    return 0


def cmd_misses(args) -> int:
    report = json.loads(Path(args.run).read_text(encoding="utf-8"))
    missed = [r for r in report["rows"] if not r["rank"] or r["rank"] > args.k]
    for r in missed:
        where = f"rank {r['rank']}" if r["rank"] else f"not in top {report['candidates']}"
        print(f"{r['id']}  {where:<16} {r['question']}")
    print(f"\n{len(missed)} of {report['questions']} questions missed the top {args.k}")
    return 0


def cmd_report(args) -> int:
    table = ev.table(args.results)
    if args.write:
        readme = ROOT / "README.md"
        text = readme.read_text(encoding="utf-8")
        if BEGIN not in text or END not in text:
            print("README.md has no results markers", file=sys.stderr)
            return 1
        readme.write_text(re.sub(f"{BEGIN}.*?{END}", lambda _: f"{BEGIN}\n{table}\n{END}", text, flags=re.S), encoding="utf-8")
    print(table)
    return 0


def cmd_ask(args) -> int:
    from .answer import answer
    from .llm import Claude

    chunks, texts = _corpus(args)
    llm = Claude()
    result = answer(
        args.question, chunks, retrieve.build(args.retriever, texts), llm,
        rerank.build(args.rerank, llm), args.k, args.candidates,
    )
    print(result.text if result.answerable else "The retrieved passages do not contain the answer.")
    print("\nsources:", ", ".join(result.citations) or "none")
    print("context:", ", ".join(result.context))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="rag_evals", description=__doc__)
    p.add_argument("--corpus", default=str(ROOT / "data" / "peps"))
    p.add_argument("--chunk-words", type=int, default=180)
    p.add_argument("--overlap", type=int, default=40)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("search", help="show the top chunks for a query (no key needed with bm25 or lsa)")
    s.add_argument("query")
    s.add_argument("--retriever", default="bm25")
    s.add_argument("-k", type=int, default=5)
    s.set_defaults(fn=cmd_search)

    s = sub.add_parser("eval", help="score a retriever, with or without a reranker, on the labelled questions")
    s.add_argument("--retriever", default="bm25")
    s.add_argument("--rerank", default="none", choices=["none", "claude", "voyage"])
    s.add_argument("--candidates", type=int, default=30, help="how many chunks the retriever passes to the reranker")
    s.add_argument("--questions", default=str(ROOT / "data" / "questions.jsonl"))
    s.add_argument("--results", default=str(ROOT / "results"))
    s.set_defaults(fn=cmd_eval)

    s = sub.add_parser("misses", help="list the questions a saved run got wrong")
    s.add_argument("run", help="a file from results/")
    s.add_argument("-k", type=int, default=5)
    s.set_defaults(fn=cmd_misses)

    s = sub.add_parser("report", help="print the table of all saved runs")
    s.add_argument("--results", default=str(ROOT / "results"))
    s.add_argument("--write", action="store_true", help="also write the table into README.md")
    s.set_defaults(fn=cmd_report)

    s = sub.add_parser("ask", help="answer a question from the corpus with Claude, with citations")
    s.add_argument("question")
    s.add_argument("--retriever", default="bm25")
    s.add_argument("--rerank", default="claude", choices=["none", "claude", "voyage"])
    s.add_argument("--candidates", type=int, default=30)
    s.add_argument("-k", type=int, default=5)
    s.set_defaults(fn=cmd_ask)

    args = p.parse_args(argv)
    try:
        return args.fn(args)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
