
import itertools, math, random
def check(n, phi):
    cube=list(itertools.product([-1,1],repeat=n))
    Ephi=sum(phi(y) for y in cube)/len(cube)
    # stability
    stab=max(abs(phi(y)-phi(y[:i]+(-y[i],)+y[i+1:])) for y in cube for i in range(n))
    def Ef(prefix):
        k=n-len(prefix); s=0
        for e in itertools.product([-1,1],repeat=k): s+=phi(prefix+e)
        return s/2**k
    worst=0; maxq=0; detgap=0
    for y in cube:
        exp_m=0; absloss=0
        for t in range(n):
            p=y[:t]
            q=n*(Ef(p+(-1,))-Ef(p+(1,)))
            maxq=max(maxq,abs(q))
            pm=(1-q*y[t])/2   # P(mistake) when E yhat = q
            exp_m+=pm/n; absloss+=abs(q-y[t])/2/n
        worst=max(worst,abs(exp_m-(phi(y)+0.5-Ephi)))
        detgap=max(detgap,abs(absloss-exp_m))
    return dict(n=n,Ephi=round(Ephi,4),stab_x_n=round(stab*n,4),max_abs_q=round(maxq,4),max_identity_err=worst,det_vs_rand=detgap)
for n in [4,6,8,10]:
    C=1.0
    phi=lambda y,n=n,C=C: min(sum(v==1 for v in y)/n,1-sum(v==1 for v in y)/n)+C/math.sqrt(n)
    print("imbalance",check(n,phi))
    phi2=lambda y,n=n: 0.5
    print("const",check(n,phi2))
# smallest C s.t. E phi >= 1/2 for n=10
n=10
cube=list(itertools.product([-1,1],repeat=n))
m=sum(min(sum(v==1 for v in y)/n,1-sum(v==1 for v in y)/n) for y in cube)/len(cube)
print("n=10 E min =",round(m,4),"needed C =",round((0.5-m)*math.sqrt(n),4))
# deterministic algorithm can be forced to err every round
print("det adversary: y_t=-sign(yhat_t) gives n mistakes")
