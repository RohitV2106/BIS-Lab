import numpy as np
cities=["A","B","C","D","E"]
d=np.array([[0,2,9,10,7],[2,0,6,4,3],[9,6,0,8,5],[10,4,8,0,6],[7,3,5,6,0]],float)
n=len(cities); rng=np.random.default_rng(9)
pher=np.ones((n,n)); eta=np.divide(1,d,out=np.zeros_like(d),where=d>0)
alpha,beta,rho,Q=1.,3.,.4,100.
def length(route): return sum(d[route[i],route[(i+1)%n]] for i in range(n))
best=None; bestlen=float("inf")
for _ in range(100):
    routes=[]
    for _a in range(20):
        route=[int(rng.integers(n))]
        while len(route)<n:
            cur=route[-1]; cand=[j for j in range(n) if j not in route]
            w=np.array([pher[cur,j]**alpha*eta[cur,j]**beta for j in cand])
            route.append(int(rng.choice(cand,p=w/w.sum())))
        routes.append(route); L=length(route)
        if L<bestlen: best,bestlen=route[:],L
    pher*=1-rho
    for route in routes:
        for i in range(n):
            a,b=route[i],route[(i+1)%n]
            pher[a,b]+=Q/length(route); pher[b,a]+=Q/length(route)
r=[cities[i] for i in best]; r.append(r[0])
print("Best route:"," -> ".join(r)); print("Total distance:",bestlen)
