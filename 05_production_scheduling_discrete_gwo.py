import numpy as np
# Fixed-route job shop. Each operation = (machine, duration).
jobs=[[(0,3),(1,2),(2,2)],[(1,2),(2,4),(0,3)],[(2,3),(0,2),(1,3)]]
ops=[(j,k) for j,job in enumerate(jobs) for k in range(len(job))]
M=len(ops); rng=np.random.default_rng(31)
def decode(keys):
    order=np.argsort(keys); mf=[0]*3; jf=[0]*len(jobs); times={}
    for q in order:
        j,k=ops[q]; m,d=jobs[j][k]; start=max(mf[m],jf[j]); end=start+d
        times[(j,k)]=(start,end); mf[m]=end; jf[j]=end
    return max(e for s,e in times.values()),times
def score(x): return decode(x)[0]
W,T=30,150; pop=rng.random((W,M))
for t in range(T):
    vals=np.array([score(x) for x in pop]); ix=np.argsort(vals)
    a,b,c=pop[ix[0]].copy(),pop[ix[1]].copy(),pop[ix[2]].copy()
    aa=2-2*t/T
    for i in range(W):
        proposals=[]
        for leader in (a,b,c):
            A=2*aa*rng.random(M)-aa; C=2*rng.random(M)
            proposals.append(leader-A*np.abs(C*leader-pop[i]))
        pop[i]=np.clip(np.mean(proposals,axis=0),0,1)
vals=np.array([score(x) for x in pop]); best=pop[vals.argmin()]
makespan,times=decode(best)
for j,job in enumerate(jobs):
    for k,(m,dur) in enumerate(job):
        s,e=times[(j,k)]
        print(f"Job {j+1} Op {k+1}: Machine {m+1}, {s}-{e}")
print("Makespan:",makespan)
