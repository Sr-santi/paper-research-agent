"""search and open: BM25 in tantivy (Rust), a small reranker, and one result per origin."""
import functools, json, re, threading
from collections import Counter

import numpy as np
import tantivy

from data import DIMS, OUT, schema

WORDS = re.compile(r"\w+")
STOP = set("the a an of in on at to for and or is are was were be by with as from that this which who what when where how it its did does do has have had".split())
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_lock = threading.Lock()


def words(s): return [w for w in WORDS.findall(s.lower()) if w not in STOP]


def passage(text, query, size=250):
    """The window of `size` words that contains most of the query's distinct words."""
    toks = text.split(); q = set(words(query))
    if len(toks) <= size: return text
    starts = range(0, len(toks) - size // 2, size // 2)
    found = [q & set(WORDS.findall(t.lower())) for t in toks]  # tokenize once: windows overlap
    best = max(starts, key=lambda s: len(set().union(*found[s:s + size])))
    return " ".join(toks[best:best + size])


def shingles(text): w = words(text)[:400]; return {tuple(w[i:i + 4]) for i in range(len(w) - 3)}


def one_per_origin(hits):
    """Merges copies (over half of their 4-word sequences shared) and keeps the earliest dated one.
    ponytail: text overlap only; follow links to the source when a live web collection is added."""
    kept = []
    for h in hits:
        s = shingles(h["text"])
        for k in kept:
            if s and len(s & k["s"]) / min(len(s), len(k["s"]) or 1) > .5:
                k["copies"] += 1
                if h["date"] and k["date"] and h["date"] < k["date"]: k.update({x: h[x] for x in ("doc", "title", "url", "date", "text")})
                break
        else: kept.append({**h, "s": s, "copies": 0})
    return kept


@functools.cache
def reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANKER, max_length=400)


class Collection:
    def __init__(self, name):
        self.name, self.vectors = name, None; self.index = tantivy.Index(schema(), path=str(OUT / "index" / name)); self.index.reload(); self.searcher = self.index.searcher()

    def _hit(self, address): d = self.searcher.doc(address); return {k: d.get_first(k) or "" for k in ("doc", "title", "url", "date", "text")}

    def bm25(self, query, n=20):
        terms = list(dict.fromkeys(words(query)))[:60]
        if not terms: return []
        return [self._hit(a) for _, a in self.searcher.search(self.index.parse_query(" ".join(terms), ["text"]), n).hits]

    def dense(self, vector, n=20):
        """The n documents whose vectors are closest to the query's."""
        if self.vectors is None:
            self.vectors = np.load(OUT / "index" / f"{self.name}.npy"); self.ids = json.loads((OUT / "index" / f"{self.name}.ids.json").read_text())
        q = np.asarray(vector, dtype=np.float32)[:DIMS]; scores = self.vectors @ (q / np.linalg.norm(q))
        return [self.get(self.ids[i]) for i in np.argsort(-scores)[:n]]

    def search(self, query, k=3, rerank=False, n=20, vector=None, bm25=True):
        """BM25, vectors, or both joined by rank (reciprocal rank fusion)."""
        lists = ([self.bm25(query, n)] if bm25 else []) + ([self.dense(vector, n)] if vector is not None else [])
        score, docs = Counter(), {}
        for hits in lists:
            for rank, h in enumerate(hits): score[h["doc"]] += 1 / (60 + rank); docs[h["doc"]] = h
        hits = one_per_origin([docs[d] for d, _ in score.most_common(n)])
        for h in hits if rerank else hits[:k]: h["passage"] = passage(h["text"], query)
        if rerank and hits:
            with _lock: scores = reranker().predict([(query, h["title"] + "\n" + h["passage"]) for h in hits], show_progress_bar=False)
            hits = [h for _, h in sorted(zip(scores, hits), key=lambda x: -x[0])]
        return hits[:k]

    def get(self, doc):
        q = tantivy.Query.term_query(self.index.schema, "doc", doc); r = self.searcher.search(q, 1).hits
        return self._hit(r[0][1]) if r else None


@functools.cache
def collection(name): return Collection(name)


async def _measure(tasks):
    from llm import QUERY, RUN, Meter, embed
    RUN.set(Meter("retrieval")); qs = [q for q in json.loads((OUT / "questions.json").read_text()) if q["split"] == "retrieval"]
    out = []
    for task in tasks:
        c, rows, mine = collection(task), Counter(), [q for q in qs if q["task"] == task]
        vectors = await embed([QUERY + q["question"] for q in mine])
        for q, v in zip(mine, vectors):
            gold = set(q["gold"])
            for name, hits in (("BM25", c.search(q["question"])), ("vectors", c.search(q["question"], vector=v, bm25=False)), ("both", c.search(q["question"], vector=v)), ("BM25 + reranker", c.search(q["question"], rerank=True))):
                found = gold & {h["doc"] for h in hits}; rows[name, "any"] += bool(found); rows[name, "share"] += len(found) / len(gold)
        for name in ("BM25", "vectors", "both", "BM25 + reranker"):
            out.append({"task": task, "search": name, "found_any": rows[name, "any"] / len(mine), "share_of_evidence": round(rows[name, "share"] / len(mine), 4), "questions": len(mine)})
            print(f"{task:11s} {name:15s} found any {rows[name, 'any'] / len(mine):5.0%}   share of evidence {rows[name, 'share'] / len(mine):5.0%}   n={len(mine)}")

    import csv
    with (OUT.parent / "results" / f"retrieval-{'-'.join(tasks)}.csv").open("w", newline="") as f: w = csv.DictWriter(f, out[0]); w.writeheader(); w.writerows(out)


if __name__ == "__main__":  # how much of the known evidence does one search find?
    import asyncio, sys
    asyncio.run(_measure(sys.argv[1:] or ["news", "regulatory", "research"]))
