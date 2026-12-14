
import csv, numpy as np
rng=np.random.default_rng(1)
def run(path,label):
    rows=list(csv.DictReader(open(path)))
    acc={}
    for r in rows:
        acc[(int(r['seed']),int(r['width']),float(r['mixture']),int(r['steps']),int(r['carry_chain']))]=int(r['correct'])/int(r['n'])
    seeds=sorted({k[0] for k in acc}); widths=sorted({k[1] for k in acc}); qs=sorted({k[2] for k in acc}); steps=sorted({k[3] for k in acc}); chains=sorted({k[4] for k in acc})
    print("##",label,"seeds",len(seeds),"widths",widths,"qs",qs,"steps",steps,"chains",chains)
    def lead(s,w,q,t): return acc[(s,w,q,t,2)]-acc[(s,w,q,t,0)]
    def qstar(vals):
        for i in range(len(qs)-1):
            a,b=vals[i],vals[i+1]
            if a<=0<b: return qs[i]+(qs[i+1]-qs[i])*(-a)/(b-a)
        return float('nan')
    for w in widths:
        for t in steps:
            M=np.array([[lead(s,w,q,t) for q in qs] for s in seeds])*100
            m=M.mean(0); bs=[]
            for _ in range(1000):
                idx=rng.integers(0,len(seeds),len(seeds)); bs.append(qstar(M[idx].mean(0)))
            bs=np.array(bs); ok=bs[~np.isnan(bs)]
            ci=(np.percentile(ok,2.5),np.percentile(ok,97.5)) if len(ok)>100 else (float('nan'),)*2
            A=(m[-1]-m[0])/2; S=(m[-1]+m[0])/2
            print("w=%d t=%d lead(q)=%s | A=%.1f s=%.1f | q*=%.3f [%.3f,%.3f] nan=%d"%(w,t,np.round(m,1).tolist(),A,S,qstar(m),ci[0],ci[1],np.isnan(bs).sum()))
run("/tmp/dc2/experiments/archive/03_answer_matched_alignment/expt_v1/results/test_metrics.csv","exp03 (two-carry minus no-carry)")
run("/tmp/dc2/experiments/archive/04_monotone_ridge_heldout_addition/expt_v1/results/test_metrics.csv","exp04")

