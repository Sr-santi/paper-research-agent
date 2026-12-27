import math,sys
# cost of one run: T turns, k new input tokens per turn, o output tokens per turn (off-peak prices, $/token)
M,H,O=.15e-6,.003e-6,.60e-6
def cost(T,k=1700,o=500,s=1500,cache=True):
    new=s+T*(k+o); re=sum(s+i*(k+o) for i in range(1,T))
    return new*M+re*(H if cache else M)+T*o*O
for T in (5,10,20,40,80): print(f"T={T} cached=${cost(T):.4f} uncached=${cost(T,cache=False):.4f} ratio={cost(T,cache=False)/cost(T):.1f}")
# closed network: N agents, Z s outside the reranker per turn, S s in it (one at a time). Exact MVA.
def mva(N,Z,S):
    Q=0
    for n in range(1,N+1):
        R=S*(1+Q); X=n/(Z+R); Q=X*R
    return X,R
S=float(sys.argv[1]); 
for Z in (3,5,10):
    print(f"Z={Z}s knee N*={(Z+S)/S:.0f}", [ (N,f"{X:.2f}/s",f"rho={X*S:.2f}",f"{235*20/X/60:.0f}min") for N in (1,4,8,16,32,64) for X,_ in [mva(N,Z,S)]])
for ms in (0.1,1,20): print(f"loop overhead {ms}ms of a 5 s turn = {ms/5000:.4%}")
