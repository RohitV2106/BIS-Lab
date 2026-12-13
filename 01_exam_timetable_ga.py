import random
# GA: chromosome[i] is the time slot assigned to exam i.
random.seed(7)
students = [{"1","2","3","4"},{"2","5","6"},{"1","5","7"},{"3","6","8"},{"4","7","8"},{"1","6","9"}]
names = ["Math","Physics","Chemistry","Biology","Programming","Statistics"]
SLOTS, POP, GENS = 4, 60, 150
def conflicts(a,b): return len(students[a] & students[b])
def fitness(ch):
    return -sum(conflicts(i,j) for i in range(len(ch)) for j in range(i+1,len(ch)) if ch[i]==ch[j])
def select(pop): return max(random.sample(pop,3), key=fitness)
def mutate(ch):
    ch=ch[:]
    for i in range(len(ch)):
        if random.random()<0.08: ch[i]=random.randrange(SLOTS)
    return ch
pop=[[random.randrange(SLOTS) for _ in names] for _ in range(POP)]
best=max(pop,key=fitness)
for g in range(GENS):
    nxt=[best[:]]
    while len(nxt)<POP:
        a,b=select(pop),select(pop); cut=random.randrange(1,len(names))
        nxt.append(mutate(a[:cut]+b[cut:]))
    pop=nxt; candidate=max(pop,key=fitness)
    if fitness(candidate)>fitness(best): best=candidate[:]
    if fitness(best)==0: break
print("Exam timetable")
for s in range(SLOTS):
    print("Slot",s+1,":",", ".join(names[i] for i,x in enumerate(best) if x==s) or "Empty")
print("Conflict penalty:",-fitness(best),"Generations:",g+1)
