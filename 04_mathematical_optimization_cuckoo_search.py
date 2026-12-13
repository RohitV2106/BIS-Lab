import numpy as np
from math import gamma, sin, pi
rng=np.random.default_rng(21)
DIM,NESTS,ITERS,BETA,PA=5,25,300,1.5,.25
def f(x): return float(np.sum(x*x))
def levy(n):
    sig=(gamma(1+BETA)*sin(pi*BETA/2)/(gamma((1+BETA)/2)*BETA*2**((BETA-1)/2)))**(1/BETA)
    u=rng.normal(0,sig,n); v=rng.normal(0,1,n)
    return u/(np.abs(v)**(1/BETA)+1e-12)
nests=rng.uniform(-10,10,(NESTS,DIM)); vals=np.array([f(x) for x in nests])
ib=vals.argmin(); best=nests[ib].copy(); bestval=vals[ib]
for _ in range(ITERS):
    for i in range(NESTS):
        x=np.clip(nests[i]+.01*levy(DIM)*(nests[i]-best),-10,10); v=f(x)
        j=int(rng.integers(NESTS))
        if v<vals[j]: nests[j]=x; vals[j]=v
    for i in np.where(rng.random(NESTS)<PA)[0]:
        nests[i]=rng.uniform(-10,10,DIM); vals[i]=f(nests[i])
    ib=vals.argmin()
    if vals[ib]<bestval: best,bestval=nests[ib].copy(),vals[ib]
print("Best solution:",np.round(best,6)); print("Minimum Sphere value:",bestval)
