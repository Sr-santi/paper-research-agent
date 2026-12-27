import time,torch,numpy as np
from sentence_transformers import CrossEncoder
dev="mps" if torch.backends.mps.is_available() else "cpu"
for name in ["cross-encoder/ms-marco-MiniLM-L-6-v2"]:
    for d in dict.fromkeys([dev,"cpu"]):
        m=CrossEncoder(name,max_length=512,device=d); p=[("who issued the first rule on capital requirements","word "*450)]*20
        m.predict(p); ts=[]
        for _ in range(10):
            t=time.perf_counter(); m.predict(p); ts.append(time.perf_counter()-t)
        print(name,d,"20 passages x 450 words",f"p50={np.median(ts)*1e3:.0f}ms max={max(ts)*1e3:.0f}ms",flush=True)
