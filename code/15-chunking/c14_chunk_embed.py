# Chunking + embedding + hybrid retrieval, in one honest file
import hashlib
import math
import re
from collections import Counter
import numpy as np

def n_tokens(text):                       # swap for the embedder's own tokenizer
    return int(len(text.split()) * 1.3)

def chunk_block(block, doc_id, max_tokens=250, overlap=40):
    """Structure-aware: split on headings, then paragraphs, then sentences.
    Tables are split by rows, with the header repeated in every piece."""
    if block["type"] == "table":
        lines = block["content"].split("\n"); head, sep, rows = lines[0], lines[1], lines[2:]
        pieces, cur = [], []
        for r in rows:
            if cur and n_tokens(" ".join([head, *cur, r])) > max_tokens:
                pieces.append("\n".join([head, sep, *cur])); cur = []
            cur.append(r)
        pieces.append("\n".join([head, sep, *cur]))
    else:
        sections = re.split(r"\n(?=Section \d+\.)", block["content"])   # your heading regex
        pieces = []
        for sec in sections:
            title = sec.split("\n", 1)[0]
            sents = re.split(r"(?<=[.!?])\s+", sec.replace("\n", " "))
            cur = []
            for s in sents:
                if cur and n_tokens(" ".join(cur + [s])) > max_tokens:
                    pieces.append(" ".join(cur))
                    tail = " ".join(cur).split()[-overlap:]          # carry context forward
                    cur = [title + " ...", " ".join(tail)]
                cur.append(s)
            pieces.append(" ".join(cur))
    return [{"id": hashlib.sha1(f"{doc_id}|{block['pages']}|{p}".encode()).hexdigest()[:12],
             "doc_id": doc_id, "pages": block["pages"], "type": block["type"], "text": p}
            for p in pieces if p.strip()]

class HybridIndex:
    """Dense vectors + BM25, fused with Reciprocal Rank Fusion."""
    def __init__(self, chunks, embed):
        self.chunks, self.embed = chunks, embed
        self.E = embed([c["text"] for c in chunks])                  # (n, d), unit norm
        self.docs = [re.findall(r"\w+", c["text"].lower()) for c in chunks]
        self.df = Counter(w for d in self.docs for w in set(d))
        self.avgdl = np.mean([len(d) for d in self.docs])

    def bm25(self, query, k1=1.5, b=0.75):
        N, q = len(self.docs), re.findall(r"\w+", query.lower())
        out = np.zeros(N)
        for i, d in enumerate(self.docs):
            tf = Counter(d)
            for w in q:
                if w in tf:
                    idf = math.log(1 + (N - self.df[w] + 0.5) / (self.df[w] + 0.5))
                    out[i] += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(d) / self.avgdl))
        return out

    def search(self, query, k=5, rrf_k=60, filters=None):
        dense = self.E @ self.embed([query])[0]
        fused = np.zeros(len(self.chunks))
        for scores in (dense, self.bm25(query)):
            for rank, i in enumerate(np.argsort(-scores)):
                fused[i] += 1 / (rrf_k + rank + 1)                   # RRF: ranks, not raw scores
        ok = [i for i in np.argsort(-fused)
              if not filters or all(self.chunks[i].get(f) == v for f, v in filters.items())]
        return [self.chunks[i] for i in ok[:k]]

if __name__ == "__main__":
    from sklearn.feature_extraction.text import HashingVectorizer
    hv = HashingVectorizer(n_features=2**14, alternate_sign=False, norm="l2")
    embed = lambda texts: hv.transform(texts).toarray()   # stand-in: use a real embedding model
    doc = [{"type": "text", "pages": [3], "content":
            "Section 5. Exclusions\nLosses caused by gradual seepage are excluded unless the insured "
            "notified the insurer within 14 days of discovery. " * 6},
           {"type": "table", "pages": [1, 2], "content": "| Claim ID | Peril |\n| --- | --- |\n" +
            "\n".join(f"| CLM-{i:05d} | {['Flood', 'Fire'][i % 2]} |" for i in range(120))}]
    chunks = [c for b in doc for c in chunk_block(b, "bordereaux_q3")]
    idx = HybridIndex(chunks, embed)
    print(len(chunks), "chunks; every table chunk keeps its header:",
          all(c["text"].startswith("| Claim ID") for c in chunks if c["type"] == "table"))
    for hit in idx.search("Is gradual seepage covered?", k=2):
        print(hit["id"], hit["pages"], hit["text"][:60])
