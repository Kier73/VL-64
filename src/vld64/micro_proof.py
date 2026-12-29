"""Fail-closed RUP/LRAT UNSAT verifier."""
from .micro_kernel import domain_digest as _H

_M=10**6
_S="vl64.unsat-proof-receipt.v1"
def _k(c,m):
 if not c:raise ValueError(m)
def _b(x):
 if isinstance(x,bytes):return x
 if isinstance(x,str):return x.encode()
 raise TypeError("type")
def _i(t):
 s=t.removeprefix("-");_k(s.isascii() and s.isdigit() and t[:2]!="-0","int");return int(t)
def _j(ps):return [_i(t) for t in ps]
def _l(t):return [p for l in t.splitlines() if (p:=l.split()) and p[0]!="c"]
def _n(ls):
 s={}
 for x in ls:
  if -x in s:return None
  s[x]=1
 return tuple(s)
def parse_dimacs_cnf(cnf):
 v=n=-1;c,u=[],[]
 for p in _l(_b(cnf).decode()):
  if p[0]=="p":_k(v<0 and len(p)==4 and p[1]=="cnf","hdr");v,n=_i(p[2]),_i(p[3]);_k(0<=v<=_M and 0<=n<=_M,"bnd");continue
  _k(v>=0,"hdr")
  for t in p:
   if (x:=_i(t)):_k(abs(x)<=v,"var");u.append(x)
   else:c.append(tuple(u));u=[]
 _k(v>=0 and not u and len(c)==n,"cnf");return v,c
def _chk(nv,cls,lns,lr):
 st=[];S=st.append
 for p in lns:
  _k(p[-1]=="0","0")
  if lr:
   i=_i(p[0]);_k(i>0 and len(p)>2,"lrat")
   if p[1]=="d":ds=_j(p[2:-1]);_k(all(x>0 for x in ds),"del");S((1,i,ds,()));continue
   ns=_j(p[1:]);_k(ns.count(0)==2,"0s");z=ns.index(0);ls,hs=ns[:z],ns[z+1:-1]
  else:d=p[0]=="d";ls=_j(p[d:-1]);_k(all(ls),"lit");i,hs=0,()
  _k(all(abs(x)<=_M for x in ls),"var")
  S((1,0,ls,()) if not lr and d else (0,i,ls,hs))
 mv=max((nv,*(abs(x) for d,_,ls,_ in st if not d for x in ls)))
 v=[0]*(2*mv+1);db,bk,mid={},{},len(cls);F=frozenset
 def P(t,x):v[x],v[-x]=1,-1;t.append(x)
 def U(t):
  for x in t:v[x]=v[-x]=0
 def A(i,c):
  db[i]=c
  if not lr:bk.setdefault(F(c),[]).append(i)
 for i,r in enumerate(cls,1):
  if (c:=_n(r)) is not None:A(i,c)
 def R(hs,t,w):
  for i,h in enumerate(hs):
   _k((c:=db.get(h)) is not None,"hint");u=0
   for x in c:
    _k(v[x]<1,"sat")
    if not v[x]:_k(not u,"nu");u=x
   if not u:_k(w and i==len(hs)-1,"cf");return 1
   P(t,u)
  return not w
 a=dl=dn=0
 for d,i,y,hs in st:
  if d:
   if lr:
    for x in y:db.pop(x,None);dl+=1
   else:
    dl+=1
    if (c:=_n(y)) is not None and (cs:=bk.get(F(c))):del db[cs.pop()]
   continue
  i=i if lr else mid+1;_k(i>mid,"id");mid=i;a+=1
  if (c:=_n(y)) is None:_k(not hs,"taut");continue
  t=[]
  for x in c:P(t,-x)
  if lr:
   nh=len(hs);np=next((k for k,h in enumerate(hs) if h<0),nh)
   if np==nh and hs:_k(R(hs,t,1),"lrat")
   else:
    _k(c,"emp");pv=c[0];R(hs[:np],t,0);gs={}
    for h in hs[np:]:
     if h<0:cr=-h;_k(cr not in gs,"dup");gs[cr]=[]
     else:gs[cr].append(h)
    for r,rc in db.items():
     if -pv in rc:
      sh=gs.pop(r,None)
      if any(q!=-pv and v[q]>0 for q in rc):_k(not sh,"blk");continue
      _k(sh is not None,"mrat");s2=[]
      for q in rc:
       if q!=-pv and not v[q]:P(s2,-q)
      _k(R(sh,s2,1),"rat");U(s2)
    _k(not gs,"rat")
  else:
   h,g=0,1
   while g and not h:
    g=0
    for rc in db.values():
     u=0
     for x in rc:
      if v[x]>0 or not v[x] and u:u=None;break
      if not v[x]:u=x
     if u==0:h=1;break
     if u:P(t,u);g=1
   _k(h,"rup")
  U(t);A(i,c);dn=dn or not c
 _k(dn,"no empty");return a,dl
def verify_unsat_proof(cnf,proof,fmt="auto"):
 cd=pd="";nv=nc=a=dl=0;f=fmt if isinstance(fmt,str) else "";e=None
 try:
  cb,pb=_b(cnf),_b(proof);ls=_l(pb.decode());cd,pd=_H("vl64.cnf.v1",cb),_H("vl64.proof.v1",pb)
  if f=="auto":p=ls[0] if ls else [];f="lrat" if p[1:2]==["d"] or p.count("0")==2 else "rup"
  else:_k(f in ("rup","lrat"),"fmt")
  nv,cls=parse_dimacs_cnf(cb);nc=len(cls);a,dl=_chk(nv,cls,ls,f=="lrat")
 except (ValueError,TypeError,UnicodeDecodeError) as x:e=str(x)
 ok=e is None
 r={"schema":_S,"status":"VERIFIED" if ok else "REJECTED","verified":ok,"format":f,"num_vars":nv,"num_clauses":nc,"steps":a,"deletions":dl,"derived_empty":ok,"cnf_digest":cd,"proof_digest":pd,"reason":e}
 r["receipt_digest"]=_H(_S,r);return r
def verify_rup(cnf,proof):return verify_unsat_proof(cnf,proof,"rup")
def verify_lrat(cnf,proof):return verify_unsat_proof(cnf,proof,"lrat")
