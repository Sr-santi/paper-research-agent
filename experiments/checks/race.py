# Three architectures, question difficulty shared across them (correlated). Round 1: 8 questions, drop if >=gap behind the best. Round 2: +8, keep best (ties: 2 stay).
import random,math
random.seed(0); sig=lambda x:1/(1+math.exp(-x))
def sim(b,gap1,gap2=3,N=20000,n=(8,8,9)):
    lost=runs=drop1=0
    for _ in range(N):
        diff=[random.gauss(0,1.5) for _ in range(sum(n))]; sc=[0]*3; alive=[0,1,2]; i=0
        for r,k in enumerate(n):
            for a in alive: sc[a]+=sum(random.random()<sig(b[a]-d) for d in diff[i:i+k])
            runs+=k*len(alive); i+=k; m=max(sc[a] for a in alive)
            if r<2: alive=[a for a in alive if m-sc[a]<(gap1,gap2)[r]]
            if r==0 and 0 not in alive: drop1+=1
        lost+=0 not in alive
    return f"best dropped round1={drop1/N:.1%} ever={lost/N:.1%} avg runs={runs/N:.0f} of 75"
p=lambda b:sum(sig(b-random.gauss(0,1.5)) for _ in range(20000))/20000
for name,b in [("all equal",(0,0,0)),("best +~15pts",(.9,0,0)),("best +~25pts",(1.5,0,0)),("two good, one ~25 worse",(0,0,-1.5))]:
    print(name,[round(p(x),2) for x in b]); 
    for g in (2,3,4): print("  gap",g,sim(b,g))
