"""Cause of the FAIL of H2 in stereo_calib_check.py: the gain H2 should show if the truth were exactly a rotation, or
exactly a row shift, on the same points with the measured residuals permuted. Result 2026-12-22: rotation +0.021 px,
shift -0.035 px (measured: +0.016, interval -0.004 to 0.035). Fitting both at once separates them: 0.20 +- 0.007 deg
against 0.01 +- 0.010 deg. H2 had too little power against zero; its FAIL stays, H2r replaces it."""
import sys; sys.argv=['x']; src=open('tools/stereo_calib_check.py').read().split('# K1\n')[0]; exec(src.replace('Path(__file__)','Path("x")'))
rng=np.random.default_rng(1); s='V2_01_easy'
Ff,K=matches(s,150); Tt,_=matches(s,200); w=fit(Ff,K); c=med(Ff,K)
def synth(fr,mode):
    out=[]
    for a,q in fr:
        res=rows(w,a,q,K)                    # noise as measured, per frame
        q0=q.copy(); q0[:,1]=a[:,1]           # perfect rows
        if mode=='rot':
            r=np.c_[(q0-K[:2,2])/np.diag(K)[:2],np.ones(len(q0))]@lie.SO3.exp(w); q0=np.c_[r[:,:2]/r[:,2:]*np.diag(K)[:2]+K[:2,2]]
        else: q0[:,1]+=c
        q0[:,1]+=rng.permutation(res); out.append((a,q0))
    return out
def gain(F,T):
    w_,c_=fit(F,K),med(F,K); d=np.array([np.median(np.abs(rows(np.zeros(3),a,q,K)-c_))-np.median(np.abs(rows(w_,a,q,K))) for a,q in T]); return d.mean()
def joint(fr):
    a,q=(np.concatenate(z) for z in zip(*fr))
    return least_squares(lambda p: rows(p[:3],a,q,K)-p[3],np.zeros(4),loss='soft_l1',f_scale=.5,x_scale=[1e-3]*3+[1]).x
for m in ('rot','shift'):
    g=[gain(synth(Ff,m),synth(Tt,m)) for _ in range(40)]; print(m,'expected H2 gain %.3f sd %.3f px'%(np.mean(g),np.std(g)))
    # joint model on synthetic data: does it separate? block bootstrap over frames
    X=synth(Ff,m); P=np.array([joint([X[i] for i in rng.integers(0,len(X),len(X))]) for _ in range(100)]); print('   joint wx deg %.3f +- %.3f, c px %.2f +- %.2f'%(P[:,0].mean()/DEG,P[:,0].std()/DEG,P[:,3].mean(),P[:,3].std()))
y=np.concatenate([(a[:,1]-K[1,2])/K[1,1] for a,_ in Ff]); print('y^2 percentiles',np.percentile(y**2,[50,90,99]).round(3),'px effect',(np.percentile(y**2,[50,90,99])*458*abs(w[0])).round(2))
