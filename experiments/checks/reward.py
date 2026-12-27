# Toy: question easy/hard, the policy sees a signal that is right 80% of the time and picks the searches m per signal.
import itertools,math
P=[(.5,lambda m:.90 if m==0 else .92),(.5,lambda m:1-.72**m if m else .02)]  # easy, hard
SIG=.8; MS=range(13)
w=lambda q,s: P[q][0]*(SIG if q==s else 1-SIG)
def ev(pol,f): return sum(w(q,s)*f(q,pol[s]) for q in (0,1) for s in (0,1))
acc=lambda pol: ev(pol,lambda q,m:P[q][1](m)); sr=lambda pol: ev(pol,lambda q,m:m)
hard=lambda pol: sum(w(1,s)*P[1][1](pol[s]) for s in (0,1))/.5
best=lambda r: max(itertools.product(MS,MS),key=lambda pol:ev(pol,r))
def show(n,pol): print(f"{n:42s} m(easy-looking,hard-looking)={pol} acc={acc(pol):.3f} hard={hard(pol):.3f} searches={sr(pol):.2f}")
show("correctness only",best(lambda q,m:P[q][1](m)))
for a in (.02,.05,.1,.2,.3): show(f"fixed penalty {a}/search",best(lambda q,m:P[q][1](m)-a*m))
show("correct x (1 + 0.1 bonus)",best(lambda q,m:P[q][1](m)*(1+.1*math.exp(-m/4))))
show("correct x exp(-0.3 m)",best(lambda q,m:P[q][1](m)*math.exp(-.3*m)))
def eapo(q,m,b=.3):
    p=P[q][1](m); return p*((1-p)+p*math.exp(-b*m))
show("correct x (d+(1-d)exp(-0.3 m))",best(eapo))
top=max(acc(p) for p in itertools.product(MS,MS))
for tol in (.01,.03): show(f"fewest searches with acc >= best-{tol}",min((p for p in itertools.product(MS,MS) if acc(p)>=top-tol),key=sr))
