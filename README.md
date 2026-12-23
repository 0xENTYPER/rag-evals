# rag-evals

A retrieval-augmented generation system where the retrieval is measured.

Most RAG demos stop at "it answered my question". This one starts from the question that decides whether the
answer can be right at all: **is the right chunk in the top 5?** It has a labelled question set, the metrics,
and a table of results, so that swapping an embedding model or adding a reranker is a change you can score.

![Figure 1. Where the right chunk landed for each retriever, over 79 labelled questions](media/ranks.png)

```mermaid
flowchart LR
  D[60 documents] --> C[section-aware chunks]
  C --> R[retriever<br/>bm25 / lsa / voyage / hybrid]
  Q[question] --> R
  R -->|top 30| X[reranker<br/>Claude or Voyage]
  X -->|top 5| A[Claude answers<br/>with chunk citations]
  R -.-> E[evaluation<br/>hit@k, MRR, nDCG]
  X -.-> E
```

## Results

79 questions over 2,209 chunks. Regenerate with `python -m rag_evals report --write`; every row comes from a
file in `results/`.

<!-- results:begin -->
| retriever | reranker | hit@1 | hit@3 | hit@5 | hit@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|---|---|
| bm25 | none | 0.215 | 0.329 | 0.430 | 0.532 | 0.295 | 0.336 |
| lsa | none | 0.139 | 0.354 | 0.430 | 0.557 | 0.263 | 0.323 |
| bm25+lsa | none | 0.190 | 0.329 | 0.405 | 0.595 | 0.292 | 0.352 |
<!-- results:end -->

The three rows above run without any API key and are the baselines: BM25 matches words, `lsa` is a dense
vector index built locally (TF-IDF reduced to 256 dimensions). They put the right chunk in the top 5 for fewer
than half of the questions, because the questions are deliberately worded differently from the documents.
That gap is what a real embedding model and a reranker are for. The rows for those appear once you run them
with your own keys (see below); this repository does not print numbers it has not measured.

One more number from the baseline runs: the right chunk is somewhere in BM25's top 30 for 73% of the
questions. A reranker reorders what the retriever found and cannot add to it, so 0.73 is the most hit@1 any
reranker can reach on top of BM25 here. `tests/test_rag.py` proves that ceiling with an oracle reranker.

## Run it

```bash
pip install -e ".[dev]"
pytest -q                                        # 24 tests, offline
python -m rag_evals search "Should I check for None with == or with is?"
python -m rag_evals eval --retriever bm25        # writes results/bm25__none.json
python -m rag_evals misses results/bm25__none.json
```

With keys, the full pipeline:

```bash
pip install -e ".[claude,voyage]"
export ANTHROPIC_API_KEY=...   VOYAGE_API_KEY=...

python -m rag_evals eval --retriever voyage                    # dense embeddings
python -m rag_evals eval --retriever bm25+voyage               # hybrid, reciprocal rank fusion
python -m rag_evals eval --retriever bm25+voyage --rerank claude
python -m rag_evals eval --retriever bm25+voyage --rerank voyage
python -m rag_evals report --write                             # puts the new rows in the table above
python tools/make_figures.py                                   # redraws the figure with the new rows

python -m rag_evals ask "Can the standard library write TOML files?" --retriever bm25+voyage
```

Anthropic does not offer an embedding model and points to Voyage AI for one, which is why embeddings use a
second key. Models are set by `ANTHROPIC_MODEL` (default `claude-haiku-5-5`), `VOYAGE_EMBED_MODEL` (default
`voyage-4`) and `VOYAGE_RERANK_MODEL` (default `rerank-3`). Document embeddings are cached in `.cache/`, so a
corpus is embedded once.

## How it works

| Stage | File | What it does |
|---|---|---|
| Chunking | `rag_evals/corpus.py` | Splits each document by its section headings, then packs paragraphs into chunks of up to 180 words with a 40-word overlap. Each chunk is indexed with its document title and section path in front. |
| Retrieval | `rag_evals/retrieve.py` | BM25 written out in full, a local dense index, Voyage embeddings, and reciprocal rank fusion to combine any two. |
| Reranking | `rag_evals/rerank.py` | Claude reads the question and all 30 candidates in one call and returns an order. Whatever comes back is repaired into a full ordering, so a bad reply can cost rank but cannot drop a candidate. |
| Evaluation | `rag_evals/evaluate.py` | hit@1/3/5/10, MRR@10 and nDCG@10, the rank before and after reranking for every question, and candidate recall. |
| Answering | `rag_evals/answer.py` | Claude answers from the top 5 chunks only and cites chunk ids. Citations that were not in the context are removed, and an answer left with none is reported as not answerable. |

## Limits

- A chunk counts as correct only if it contains the labelled evidence text. Another chunk that also answers
  the question is scored as a miss, so the numbers are a floor.
- 79 questions is enough to compare configurations that differ by several points, not ones that differ by one.
- The Claude and Voyage paths are covered by tests against stand-ins for the model. They have not been run
  against the live APIs from this repository's CI, which has no keys.

## Data

See [data/README.md](data/README.md). Code is MIT; the documents are public domain or CC0.
