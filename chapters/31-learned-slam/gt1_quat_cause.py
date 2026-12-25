"""GT1 (open): the 273 quaternion misses of gt1_reconstruct.py's best candidate. Post hoc tests, 2026-12-21, run first
in a scratch copy, then saved here unchanged in logic. Output: gt1_quat_cause.out.
(1) Stamp-matched rows only (4495; no interpolation): camera quaternion of R_CW from EuRoC's q_WB (raw or normalised),
    built by the homogeneous or 1-2(y2+z2) matrix formula or by quaternion product with q_BC, inverted by 4x4 inverse or
    transpose, extracted by six methods (always-trace, copysign-diagonal, transformations.py eigenvector and Shepperd,
    scipy, w = sqrt(1 - |xyz|^2)). Pass for a variant: every matched row's quaternion within half a printed digit.
(2) The implied trace error 4(w_auth^2 - w_ours^2) on small-|w| rows against EuRoC's own quaternion norm error.
(3) Intermediate rounding: R_WC (with position) or R_CW rounded to 8..12 decimals before extraction, all 6439 rows.
Run: OMP_NUM_THREADS=1 python chapters/31-learned-slam/gt1_quat_cause.py > chapters/31-learned-slam/gt1_quat_cause.out"""
import itertools
import sys
from pathlib import Path

import numpy as np
HERE=Path(__file__).resolve().parent
src=open(HERE/'gt1_reconstruct.py').read().split('data = {s: load(s)')[0]
g={'__file__':str(HERE/'gt1_reconstruct.py'),'__name__':'g'}; exec(src,g)
from slamfoundry import datasets
from scipy.spatial.transform import Rotation as Rot
def qmul(a,b):
    w1,x1,y1,z1=a.T; w2,x2,y2,z2=b.T
    return np.stack([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2],1)
def mat_nonhom(q):  # 1-2(y2+z2) form, no normalisation
    w,x,y,z=q.T
    return np.stack([np.stack([1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],1),np.stack([2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],1),np.stack([2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],1)],1)
def mat_hom(q):
    w,x,y,z=q.T
    return np.stack([np.stack([w*w+x*x-y*y-z*z,2*(x*y-w*z),2*(x*z+w*y)],1),np.stack([2*(x*y+w*z),w*w-x*x+y*y-z*z,2*(y*z-w*x)],1),np.stack([2*(x*z-w*y),2*(y*z+w*x),w*w-x*x-y*y+z*z],1)],1)
def ext_trace(m):  # always trace branch
    w=np.sqrt(np.maximum(0,1+np.trace(m,axis1=1,axis2=2)))/2
    return np.stack([w,(m[:,2,1]-m[:,1,2])/(4*w),(m[:,0,2]-m[:,2,0])/(4*w),(m[:,1,0]-m[:,0,1])/(4*w)],1)
def ext_abs(m):   # w and |xyz| from diagonal sqrt, signs from antisym (copysign)
    t=np.trace(m,axis1=1,axis2=2)
    w=np.sqrt(np.maximum(0,1+t))/2
    x=np.copysign(np.sqrt(np.maximum(0,1+m[:,0,0]-m[:,1,1]-m[:,2,2]))/2, m[:,2,1]-m[:,1,2])
    y=np.copysign(np.sqrt(np.maximum(0,1-m[:,0,0]+m[:,1,1]-m[:,2,2]))/2, m[:,0,2]-m[:,2,0])
    z=np.copysign(np.sqrt(np.maximum(0,1-m[:,0,0]-m[:,1,1]+m[:,2,2]))/2, m[:,1,0]-m[:,0,1])
    return np.stack([w,x,y,z],1)
def ext_eig(m): 
    M=np.tile(np.eye(4),(len(m),1,1)); M[:,:3,:3]=m; return np.array([g['quat_from_matrix'](x,False) for x in M])
def ext_prec(m):
    M=np.tile(np.eye(4),(len(m),1,1)); M[:,:3,:3]=m; return np.array([g['quat_from_matrix'](x,True) for x in M])
def ext_scipy(m): return Rot.from_matrix(m).as_quat()[:,[3,0,1,2]]
def ext_sqrtw(m): # xyz from eig, w = sqrt(1-|xyz|^2)
    q=ext_eig(m); q[:,0]=np.sqrt(np.maximum(0,1-np.sum(q[:,1:]**2,1))); return q
EXT=dict(trace=ext_trace,absdiag=ext_abs,eig=ext_eig,prec=ext_prec,scipy=ext_scipy,sqrtw=ext_sqrtw)
D=[]
for s in g['SEQS']:
    nt,a,tol,raw,ns=g['load'](s); T_BC=datasets._yaml_T(datasets.euroc_dir(s)/"cam0"/"sensor.yaml")
    j=np.searchsorted(ns,nt); j=np.minimum(j,len(ns)-1); m=ns[j]==nt
    D.append((a[m],tol[m],raw[j[m]],T_BC))
qBC_eig=ext_eig(D[0][3][None,:3,:3])
for qin,build,where,ext in itertools.product(['raw','norm'],['hom','nonhom','qprod'],['inv-mat','transpose'],EXT):
    if build=='qprod' and where!='inv-mat': continue
    ok=0; okw=0; nsm=0
    for a,tol,r,T in D:
        q=r[:,4:8].copy()
        if qin=='norm': q/=np.linalg.norm(q,axis=1)[:,None]
        if build=='qprod':
            qc=qmul(q,np.repeat(qBC_eig,len(q),0)); Q=qc*np.array([1,-1,-1,-1])
            if ext!='eig': continue
        else:
            RWB=mat_hom(q) if build=='hom' else mat_nonhom(q); RWC=RWB@T[:3,:3]
            if where=='inv-mat':
                M=np.tile(np.eye(4),(len(q),1,1)); M[:,:3,:3]=RWC; M[:,:3,3]=r[:,1:4]; RCW=np.linalg.inv(M)[:,:3,:3]
            else: RCW=np.transpose(RWC,(0,2,1))
            Q=EXT[ext](RCW)
        Q=Q*np.where(np.sum(Q*a[:,3:7],1)<0,-1,1)[:,None]
        e=np.abs(Q-a[:,3:7])<=tol[:,3:7]
        ok+=e.all(1).sum(); sm=np.abs(a[:,3])<0.1; nsm+=sm.sum(); okw+=e.all(1)[sm].sum()
    print(f"{qin:4s} {build:6s} {where:9s} {ext:7s}: quaternions ok {ok}/4495, small-w ok {okw}/{nsm}",flush=True)
print('--- implied trace error vs features, small-w matched rows')
X=[]
for a,tol,r,T in D:
    q=r[:,4:8]/np.linalg.norm(r[:,4:8],axis=1)[:,None]
    RCW=np.transpose(mat_hom(q)@T[:3,:3],(0,2,1)); Q=ext_eig(RCW); Q*=np.where(np.sum(Q*a[:,3:7],1)<0,-1,1)[:,None]
    wa=np.abs(a[:,3]); sm=wa<0.02
    dtr=4*(a[:,3]**2-Q[:,0]**2)
    dq=np.sum(r[:,4:8]**2,1)-1
    for i in np.where(sm)[0]: X.append((wa[i],dtr[i],dq[i],*(a[i,4:7]-Q[i,1:])))
X=np.array(X); o=np.argsort(X[:,0])
for row in X[o][:25]: print(' '.join(f"{v:+.2e}" for v in row))
print('corr dtr~dq',np.corrcoef(X[:,1],X[:,2])[0,1])

print('--- (3) intermediate rounding, all 6439 rows')
qfm=g['quat_from_matrix']
def mats(raw,ns,nt,T_BC):
    p=raw[:,1:4]; R=Rot.from_quat(raw[:,[5,6,7,4]])
    k=np.clip(np.searchsorted(ns,nt,side="right")-1,0,len(ns)-2); w=(nt-ns[k])/(ns[k+1]-ns[k]); k1=k+1
    v=R.as_rotvec(); RI=Rot.from_rotvec((1-w)[:,None]*v[k]+w[:,None]*v[k1])
    M=np.tile(np.eye(4),(len(nt),1,1)); M[:,:3,:3]=RI.as_matrix()@T_BC[:3,:3]
    M[:,:3,3]=p[k]*(1-w)[:,None]+p[k1]*w[:,None]+RI.apply(T_BC[:3,3]); return M
D={}
for s in g['SEQS']:
    nt,a,tol,raw,ns=g['load'](s); T_BC=datasets._yaml_T(datasets.euroc_dir(s)/"cam0"/"sensor.yaml")
    D[s]=(a,tol,mats(raw,ns,nt,T_BC))
for where in ['WC','CW','none']:
  for dec in ([None] if where=='none' else [8,9,10,11,12]):
    for conv in ['precise','eig','scipy']:
        tot=0; qbad=0; pbad=0
        for s,(a,tol,M) in D.items():
            M=M.copy()
            if where=='WC': M[:,:3,:]=np.round(M[:,:3,:],dec); Mi=np.linalg.inv(M)
            elif where=='CW': Mi=np.linalg.inv(M); Mi[:,:3,:3]=np.round(Mi[:,:3,:3],dec)
            else: Mi=np.linalg.inv(M)
            if conv=='scipy': Q=Rot.from_matrix(Mi[:,:3,:3]).as_quat()[:,[3,0,1,2]]
            else: Q=np.array([qfm(x, conv=='precise') for x in Mi])
            Q*=np.where(np.sum(Q*a[:,3:7],1)<0,-1,1)[:,None]
            out=np.column_stack([M[:,:3,3],Q]); err=np.abs(out-a)
            ok=(err<=tol).all(1); tot+=ok.sum(); pbad+=(err[:,:3]>tol[:,:3]).any(1).sum(); qbad+=(err[:,3:]>tol[:,3:]).any(1).sum()
        print(where,dec,conv,'rows ok',tot,'/6439 pos-miss',pbad,'quat-miss',qbad,flush=True)
