"""
Pure-Python BM25 — direct port of improving-rag/advanced_rag_shopping.ipynb
cell 6a7fcb05, unchanged. Used for the sparse half of hybrid search (M4).

Milvus stored per-doc sparse vectors natively and fused them with dense
results via AnnSearchRequest + RRFRanker/WeightedRanker. Chroma has no
sparse-vector index, so store.py fuses these two ranked lists itself in
Python (see retrieval.py:retrieve_hybrid) — same math, no Milvus required.
"""
import math
from collections import Counter


class BM25:
    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.vocab = {}
        self.idf = {}

    def _tok(self, t):
        return t.lower().split()

    def fit(self, corpus):
        tok = [self._tok(d) for d in corpus]
        self._lens = [len(t) for t in tok]
        self.avgdl = sum(self._lens) / max(len(tok), 1)
        N = len(tok)
        df = Counter()
        self._tf = []
        for tokens in tok:
            tf = Counter(tokens)
            for t in set(tokens):
                if t not in self.vocab:
                    self.vocab[t] = len(self.vocab)
                df[self.vocab[t]] += 1
            self._tf.append({self.vocab[t]: c for t, c in tf.items() if t in self.vocab})
        for t, idx in self.vocab.items():
            n = df[idx]
            self.idf[idx] = math.log((N - n + 0.5) / (n + 0.5) + 1)
        return self

    def encode_docs(self):
        out = []
        for i in range(len(self._tf)):
            dl = self._lens[i]
            norm = self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1))
            out.append({idx: float(self.idf.get(idx, 0) * f * (self.k1 + 1) / (f + norm))
                        for idx, f in self._tf[i].items()})
        return out

    def encode_query(self, q):
        return {self.vocab[t]: float(self.idf.get(self.vocab[t], 1))
                for t in set(self._tok(q)) if t in self.vocab}

    def score_all(self, doc_sparse_vecs, query):
        """Score every doc against a query — dot product of sparse vectors,
        equivalent to what Milvus computed server-side with metric_type='IP'
        on the sparse_vector field. Returns {doc_index: score} for docs with
        any term overlap (0-score docs omitted, same as an IP index would)."""
        q_vec = self.encode_query(query)
        if not q_vec:
            return {}
        scores = {}
        for i, dvec in enumerate(doc_sparse_vecs):
            s = sum(w * q_vec[t] for t, w in dvec.items() if t in q_vec)
            if s > 0:
                scores[i] = s
        return scores
