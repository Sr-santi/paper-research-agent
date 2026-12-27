import sys,time,resource,os,tempfile,random
import numpy as np
which,n,L=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
rng=np.random.default_rng(0); V=200_000
w=np.array([f"w{i}" for i in range(V)]); p=1/np.arange(1,V+1); p/=p.sum()
docs=[" ".join(w[rng.choice(V,L,p=p)]) for _ in range(n)]
qs=[" ".join(w[rng.integers(50,20000,8)]) for _ in range(200)]
base=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
t=time.perf_counter()
if which=="tantivy":
    import tantivy
    b=tantivy.SchemaBuilder(); b.add_integer_field("id",stored=True); b.add_text_field("body"); s=b.build()
    ix=tantivy.Index(s,path=tempfile.mkdtemp()); wr=ix.writer(256_000_000)
    for i,d in enumerate(docs): wr.add_document(tantivy.Document(id=i,body=d))
    wr.commit(); wr.wait_merging_threads(); ix.reload(); se=ix.searcher(); build=time.perf_counter()-t
    f=lambda q: se.search(ix.parse_query(q,["body"]),5).hits
else:
    import bm25s
    tok=bm25s.tokenize(docs,stopwords=None,show_progress=False); r=bm25s.BM25(); r.index(tok,show_progress=False); build=time.perf_counter()-t
    f=lambda q: r.retrieve(bm25s.tokenize([q],stopwords=None,show_progress=False),k=5,show_progress=False)
ts=[]
for q in qs:
    a=time.perf_counter(); f(q); ts.append(time.perf_counter()-a)
peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(f"{which} docs={n} words={L} build={build:.1f}s query_p50={np.median(ts)*1e3:.2f}ms p95={np.percentile(ts,95)*1e3:.2f}ms rss_before={base/1e6:.0f}MB peak={peak/1e6:.0f}MB")
