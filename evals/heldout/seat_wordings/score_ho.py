import json,sys
from collections import Counter
W=sys.argv[1]
h=json.load(open(sys.argv[2])); o=[json.load(open(f"{W}/ho_{v}.json")) for v in (0,1)]
def match(lab,got,order):
    if isinstance(got,str) or len(lab)!=len(got): return False
    def eq(l,g): return l[1]==g[1] and (l[0] is None or l[0]==g[0])
    if order: return all(eq(l,g) for l,g in zip(lab,got))
    # unordered: greedy multiset match (ids None are wildcards)
    g=list(map(tuple,got))
    for l in sorted(lab,key=lambda l:l[0] is None):
        for x in g:
            if eq(l,x): g.remove(x); break
        else: return False
    return True
def kinds(lab,got): return not isinstance(got,str) and Counter(l[1] for l in lab)==Counter(g[1] for g in got)
def kindset(lab,got): return not isinstance(got,str) and {l[1] for l in lab}=={g[1] for g in got}
res=[]
for s in h:
    r=[(match(s["seats"],x[s["id"]],s["ordered"]),match(s["seats"],x[s["id"]],False),kinds(s["seats"],x[s["id"]]),kindset(s["seats"],x[s["id"]])) for x in o]
    res.append((s,r))
for v in (0,1):
    print("switch",v,"exact(in order where stated)",sum(r[v][0] for _,r in res),"exact set",sum(r[v][1] for _,r in res),"kinds multiset",sum(r[v][2] for _,r in res),"kinds distinct",sum(r[v][3] for _,r in res),"of",len(res))
fam=Counter(); famn=Counter()
for s,r in res: famn[s["family"]]+=1; fam[s["family"],0]+=r[0][0]; fam[s["family"],1]+=r[1][0]
for k in famn: print(f"  {k:18s} n={famn[k]} off={fam[k,0]} on={fam[k,1]}")
print("WORSE (off exact, on not):")
for s,r in res:
    if r[0][0] and not r[1][0]: print(" ",s["id"],s["instruction"],"| want",s["seats"],"| on",o[1][s["id"]])
print("WRONG with switch on:")
for s,r in res:
    if not r[1][0] and not r[0][0]: print(" ",s["id"],"ord" if s["ordered"] else "",s["instruction"],"| want",s["seats"],"| off",o[0][s["id"]],"| on",o[1][s["id"]],"| kinds_ok" if r[1][2] else "")
