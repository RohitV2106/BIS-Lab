import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
rng=np.random.default_rng(11)
X,y=load_breast_cancer(return_X_y=True)
Xa,Xv,ya,yv=train_test_split(X,y,test_size=.25,random_state=11,stratify=y)
sc=StandardScaler(); Xa=sc.fit_transform(Xa); Xv=sc.transform(Xv)
# Particle position = [hidden-layer neurons, log10(alpha)]
lo=np.array([8.,-5.]); hi=np.array([80.,-1.]); n=8
pos=rng.uniform(lo,hi,(n,2)); vel=rng.uniform(-1,1,(n,2))
def score(p):
    model=MLPClassifier(hidden_layer_sizes=(int(round(p[0])),),alpha=10**p[1],
                        max_iter=350,early_stopping=True,random_state=5)
    model.fit(Xa,ya); return accuracy_score(yv,model.predict(Xv))
pb=pos.copy(); ps=np.array([score(p) for p in pos])
gb=pb[ps.argmax()].copy(); gs=ps.max()
for _ in range(10):
    for i in range(n):
        r1,r2=rng.random(2),rng.random(2)
        vel[i]=.65*vel[i]+1.5*r1*(pb[i]-pos[i])+1.5*r2*(gb-pos[i])
        pos[i]=np.clip(pos[i]+vel[i],lo,hi); v=score(pos[i])
        if v>ps[i]: pb[i]=pos[i].copy(); ps[i]=v
    if ps.max()>gs: gb=pb[ps.argmax()].copy(); gs=ps.max()
print("Best validation accuracy:",round(float(gs),4))
print("Hidden units:",int(round(gb[0])),"alpha:",10**gb[1])
