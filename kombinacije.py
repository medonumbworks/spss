import hashlib, hmac, itertools

# Javna oznaka — nema NIKAKVE veze s generatorom lutrije; služi samo za ponovljivost.
LABEL = b"Sve ili nista|CSPRNG neinvertibilan|jednake sanse|2026-12-07|kolo-341|v2"
print("Oznaka:", LABEL.decode())
print("SHA-256(oznaka):", hashlib.sha256(LABEL).hexdigest())

def stream(seed):
    ctr=0
    while True:
        block=hmac.new(seed, ctr.to_bytes(8,'big'), hashlib.sha256).digest()
        for b in block: yield b
        ctr+=1

def uniform_combo(gen):
    # nepristran izbor 11 od 22 preko rejection samplinga po indeksima
    pool=list(range(1,23)); chosen=[]
    need=11
    while len(chosen)<11:
        # uzmi jednolik broj iz [0, len(pool)) bez modulo-pristranosti
        m=len(pool); limit=256-(256%m)
        while True:
            x=next(gen)
            if x<limit:
                idx=x%m; break
        chosen.append(pool.pop(idx))
    return tuple(sorted(chosen))

seed=hashlib.sha256(LABEL).digest()
gen=stream(seed)

accepted=[]
allset=set(range(1,23))
while len(accepted)<6:
    c=uniform_combo(gen)
    cs=set(c)
    comp=allset-cs
    if any(set(a)==cs for a in accepted): continue          # ne ponavljaj
    if any(set(a)==comp for a in accepted): continue          # NE igraj komplement već prihvaćene
    if accepted and not all(4<=len(cs & set(a))<=7 for a in accepted): continue  # kozmetički razmak listića
    accepted.append(c)

print("\nListić | Kombinacija (11 od 22) | Zbroj | Komplement (NE igrati uz nju)")
for i,c in enumerate(accepted,1):
    comp=sorted(allset-set(c))
    print(f"{i} | {', '.join(f'{n:2d}' for n in c)} | {sum(c):3d} | {', '.join(str(n) for n in comp)}")

print("\nParno preklapanje listića:")
for i in range(len(accepted)):
    for j in range(i+1,len(accepted)):
        print(f"  {i+1}-{j+1}: {len(set(accepted[i])&set(accepted[j]))}", end="")
print()
