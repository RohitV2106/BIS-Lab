import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import StratifiedKFold,cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
rng=np.random.default_rng(51)
# Replace this synthetic matrix with real samples x genes and disease labels.
X,y=make_classification(n_samples=180,n_features=60,n_informative=10,
                        n_redundant=5,n_classes=2,class_sep=1.2,random_state=51)
G=X.shape[1]; POP,GENS=30,35; cv=StratifiedKFold(4,shuffle=True,random_state=51)
def express(chromosome):
    # Gene-expression step: genotype (binary string) -> phenotype (selected genes).
    ids=np.flatnonzero(chromosome==1)
    return ids if len(ids) else np.array([np.var(X,axis=0).argmax()])
def fitness(ch):
    ids=express(ch)
    clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight="balanced"))
    acc=cross_val_score(clf,X[:,ids],y,cv=cv,scoring="accuracy").mean()
    return acc-.02*len(ids)/G
def select(pop):
    ids=rng.choice(len(pop),3,replace=False)
    return pop[max(ids,key=lambda i:fitness(pop[i]))].copy()
def cross(a,b): return np.where(rng.random(G)<.5,a,b)
def mutate(x): return np.logical_xor(x,rng.random(G)<.03).astype(int)
pop=rng.integers(0,2,(POP,G)); best=max(pop,key=fitness).copy()
for _ in range(GENS):
    nxt=[best.copy()]
    while len(nxt)<POP: nxt.append(mutate(cross(select(pop),select(pop))))
    pop=np.array(nxt); candidate=max(pop,key=fitness)
    if fitness(candidate)>fitness(best): best=candidate.copy()
ids=express(best)
model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight="balanced"))
model.fit(X[:,ids],y)
print("Selected gene count:",len(ids)); print("Gene indices:",ids.tolist())
print("Penalized CV fitness:",round(float(fitness(best)),4))
print("Training accuracy (not held-out test accuracy):",round(float(np.mean(model.predict(X[:,ids])==y)),4))
