"""search and open: BM25 in tantivy (Rust), a small reranker, and one result per origin."""
import functools, json, re, threading
from collections import Counter

import tantivy

from data import OUT, schema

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
    best = max(starts, key=lambda s: len(q & set(words(" ".join(toks[s:s + size])))))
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
        self.index = tantivy.Index(schema(), path=str(OUT / "index" / name)); self.index.reload(); self.searcher = self.index.searcher()

    def _hit(self, address): d = self.searcher.doc(address); return {k: d.get_first(k) or "" for k in ("doc", "title", "url", "date", "text")}

    def bm25(self, query, n=20):
        terms = list(dict.fromkeys(words(query)))[:60]
        if not terms: return []
        return [self._hit(a) for _, a in self.searcher.search(self.index.parse_query(" ".join(terms), ["text"]), n).hits]

    def search(self, query, k=3, rerank=True, n=20):
        hits = one_per_origin(self.bm25(query, n))
        for h in hits: h["passage"] = passage(h["text"], query)
        if rerank and hits:
            with _lock: scores = reranker().predict([(query, h["title"] + "\n" + h["passage"]) for h in hits], show_progress_bar=False)
            hits = [h for _, h in sorted(zip(scores, hits), key=lambda x: -x[0])]
        return hits[:k]

    def get(self, doc):
        q = tantivy.Query.term_query(self.index.schema, "doc", doc); r = self.searcher.search(q, 1).hits
        return self._hit(r[0][1]) if r else None


@functools.cache
def collection(name): return Collection(name)


if __name__ == "__main__":  # free: how much of the known evidence does one search find?
    import sys, time
    qs = [q for q in json.loads((OUT / "questions.json").read_text()) if q["split"] == "retrieval"]
    for task in sys.argv[1:] or ["news", "regulatory", "research"]:
        c, rows = collection(task), Counter(); mine = [q for q in qs if q["task"] == task]; t = time.time()
        for q in mine:
            gold = set(q["gold"])
            for name, hits in (("BM25", c.bm25(q["question"], 3)), ("BM25, one per origin", c.search(q["question"], rerank=False)), ("BM25 + reranker", c.search(q["question"]))):
                found = gold & {h["doc"] for h in hits}
                rows[name, "any"] += bool(found); rows[name, "share"] += len(found) / len(gold)
        for name in ("BM25", "BM25, one per origin", "BM25 + reranker"):
            print(f"{task:11s} {name:22s} found any {rows[name, 'any'] / len(mine):5.0%}   share of evidence {rows[name, 'share'] / len(mine):5.0%}   n={len(mine)}")
        print(f"{'':11s} {time.time() - t:.0f} s")
