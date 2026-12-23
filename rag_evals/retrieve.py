"""Retrievers. Each one takes a query and returns chunk indices, best first.

bm25    lexical baseline (Okapi BM25, written out below)
lsa     dense vectors built locally: TF-IDF -> truncated SVD. No network, no key.
voyage  dense vectors from the Voyage API, cached on disk
hybrid  reciprocal rank fusion of any two of the above
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

TOKEN = re.compile(r"[a-z0-9_]+")
STOP = frozenset(
    "a an and are as at be by can do does for from how i in is it its my of on or should so that the "
    "this to was what when where which who why will with".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int) -> list[int]: ...


class BM25:
    name = "bm25"

    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75):
        from scipy.sparse import csr_matrix

        docs = [tokenize(t) for t in texts]
        self.vocab: dict[str, int] = {}
        rows, cols, vals = [], [], []
        for i, doc in enumerate(docs):
            counts: dict[int, int] = {}
            for tok in doc:
                j = self.vocab.setdefault(tok, len(self.vocab))
                counts[j] = counts.get(j, 0) + 1
            rows += [i] * len(counts)
            cols += list(counts)
            vals += list(counts.values())
        n = len(docs)
        tf = csr_matrix((vals, (rows, cols)), shape=(n, len(self.vocab)), dtype=np.float32)
        lengths = np.asarray(tf.sum(axis=1)).ravel()
        df = np.bincount(tf.indices, minlength=len(self.vocab))
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        norm = k1 * (1 - b + b * lengths / lengths.mean())
        tf = tf.tocoo()
        weight = tf.data * (k1 + 1) / (tf.data + norm[tf.row]) * idf[tf.col]
        self.matrix = csr_matrix((weight, (tf.row, tf.col)), shape=tf.shape).tocsc()

    def scores(self, query: str) -> np.ndarray:
        cols = [self.vocab[t] for t in set(tokenize(query)) if t in self.vocab]
        if not cols:
            return np.zeros(self.matrix.shape[0], dtype=np.float32)
        return np.asarray(self.matrix[:, cols].sum(axis=1)).ravel()

    def search(self, query: str, k: int) -> list[int]:
        return top_k(self.scores(query), k)


def top_k(scores: np.ndarray, k: int) -> list[int]:
    k = min(k, len(scores))
    part = np.argpartition(-scores, k - 1)[:k]
    return [int(i) for i in part[np.lexsort((part, -scores[part]))]]      # ties broken by index: deterministic


class Dense:
    """Cosine search over any matrix of unit vectors, with a function that embeds the query."""

    def __init__(self, name: str, vectors: np.ndarray, embed_query):
        self.name = name
        self.vectors = vectors
        self.embed_query = embed_query

    def search(self, query: str, k: int) -> list[int]:
        return top_k(self.vectors @ self.embed_query(query), k)


def lsa(texts: Sequence[str], dims: int = 256, seed: int = 0) -> Dense:
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize

    tfidf = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False, sublinear_tf=True, min_df=2)
    svd = TruncatedSVD(n_components=dims, random_state=seed)
    vectors = normalize(svd.fit_transform(tfidf.fit_transform(texts))).astype(np.float32)

    def embed(query: str) -> np.ndarray:
        return normalize(svd.transform(tfidf.transform([query])))[0].astype(np.float32)

    return Dense("lsa", vectors, embed)


def voyage(texts: Sequence[str], model: str | None = None, cache_dir: str | Path = ".cache") -> Dense:
    """Document vectors are computed once and cached by content hash; queries are embedded live."""
    import voyageai

    model = model or os.environ.get("VOYAGE_EMBED_MODEL", "voyage-4")
    client = voyageai.Client()                               # reads VOYAGE_API_KEY
    digest = hashlib.sha256(("\x1e".join(texts) + model).encode()).hexdigest()[:16]
    path = Path(cache_dir) / f"{model}-{digest}.npy"
    if path.exists():
        vectors = np.load(path)
    else:
        rows: list[list[float]] = []
        for start in range(0, len(texts), 64):
            batch = list(texts[start:start + 64])
            rows += client.embed(batch, model=model, input_type="document").embeddings
        vectors = np.asarray(rows, dtype=np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, vectors)

    def embed(query: str) -> np.ndarray:
        v = np.asarray(client.embed([query], model=model, input_type="query").embeddings[0], dtype=np.float32)
        return v / np.linalg.norm(v)

    return Dense(model, vectors, embed)


class Hybrid:
    """Reciprocal rank fusion: score = sum over retrievers of 1 / (c + rank)."""

    def __init__(self, parts: Sequence[Retriever], c: int = 60, depth: int = 100):
        self.parts, self.c, self.depth = list(parts), c, depth
        self.name = "+".join(p.name for p in parts)

    def search(self, query: str, k: int) -> list[int]:
        fused: dict[int, float] = {}
        for part in self.parts:
            for rank, idx in enumerate(part.search(query, self.depth)):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (self.c + rank + 1)
        return [i for i, _ in sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def build(name: str, texts: Sequence[str]) -> Retriever:
    """'bm25', 'lsa', 'voyage', or two of them joined with '+', e.g. 'bm25+voyage'."""
    makers = {"bm25": BM25, "lsa": lsa, "voyage": voyage}
    parts = name.split("+")
    unknown = [p for p in parts if p not in makers]
    if unknown:
        raise ValueError(f"unknown retriever {unknown[0]!r}: choose from {', '.join(makers)}, or join two with '+'")
    built = [makers[p](texts) for p in parts]
    return built[0] if len(built) == 1 else Hybrid(built)
