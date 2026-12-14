import csv, numpy as np
D="/tmp/dc2/experiments/archive/06_compositional_carry_marginal_matched/expt_v1/results/cell_test_metrics.csv"
# clone first: git clone --depth 1 https://github.com/brando90/the-difficulty-confound /tmp/dc2
acc={}
for r in csv.DictReader(open(D)):
    acc[(int(r['seed']),int(r['width']),float(r['mixture']),int(r['steps']),int(r['cell_id']))]=int(r['correct'])/int(r['n'])
seeds=sorted({k[0] for k in acc}); widths=sorted({k[1] for k in acc}); qs=sorted({k[2] for k in acc}); steps=sorted({k[3] for k in acc})
rng=np.random.default_rng(0)
lead=lambda s,w,q,t: acc[(s,w,q,t,3)]-0.5*(acc[(s,w,q,t,1)]+acc[(s,w,q,t,2)])
def qstar(v):
    for i in range(len(qs)-1):
        a,b=v[i],v[i+1]
        if a<=0<b: return qs[i]+(qs[i+1]-qs[i])*(-a)/(b-a)
    return float('nan')
for w in widths:
    for t in steps:
        M=np.array([[lead(s,w,q,t) for q in qs] for s in seeds])*100; m=M.mean(0)
        bs=np.array([qstar(M[rng.integers(0,len(seeds),len(seeds))].mean(0)) for _ in range(1000)]); ok=bs[~np.isnan(bs)]
        print(w,t,np.round(m,1).tolist(),"A=%.1f s=%.1f q*=%.3f [%.3f,%.3f]"%((m[-1]-m[0])/2,(m[-1]+m[0])/2,qstar(m),np.percentile(ok,2.5),np.percentile(ok,97.5)))
