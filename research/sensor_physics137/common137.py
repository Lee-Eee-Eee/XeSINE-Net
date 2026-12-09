import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
from pathlib import Path
import hashlib,json,time
import numpy as np,torch
from model137 import Physics137
torch.set_num_threads(1)
H=Path('/home/researcher');R=H/'rep900_sensor_physics137';P=R/'prepared137';OLD=H/'rep900_sensor_geometry136/run_frozen136'
def read(p):return json.loads(Path(p).read_text())
def load(p):
    with np.load(p) as z:return {k:z[k] for k in z.files}
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def save(p,x):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');q.replace(p)
def setup(held,scenario,tag):
    a=load(P/f'artifacts_L{held}.npz');d=load(P/f'data_L{held}.npz');m=Physics137(a)
    pre=read(P/'preflight137.json');assert pre['numerical_state']=='passed' and pre['model_sha256']==sha(R/'model137.py')
    sel=read(OLD/f'selection_L{held}.json')
    if tag=='zero':channels=[]
    else:
        obj,n=tag.rsplit('_',1);channels=sorted(sel['orders'][obj]['order'][:int(n)])
    mat=load(OLD/'geometry136.npz');sm=mat['response_matrix'][channels];aw=mat['ao_weights']
    lay=d['layout'];ref=a['eq_q'][lay]@sm.T
    obs=(d['fields'][:,:17,2]@sm.T)/ref[:,None]-1
    if scenario=='lag_noise':
        keep=np.exp(-1.)
        for j in range(1,17):obs[:,j]=keep*obs[:,j-1]+(1-keep)*((d['fields'][:,j,2]@sm.T)/ref-1)
        # Exactly the same per-channel noise stream as 136 (24 draws/frame).
        for i,cid in enumerate(d['ids']):
            seed=int(hashlib.sha256(('136:'+str(cid)).encode()).hexdigest()[:8],16)
            obs[i]+=np.random.default_rng(seed).normal(0,.005,(17,24))[:,channels]
    elif scenario!='ideal':raise ValueError(scenario)
    fi=d['fit'];va=d['selection'];ev=d['evaluation']
    assert not(set(d['group'][fi])&set(d['group'][va]) or set(d['group'][fi])&set(d['group'][ev]) or set(d['group'][va])&set(d['group'][ev]))
    assert not any(str(x).startswith(('N06','N07')) for x in d['ids'])
    eq=np.concatenate([a['eq_ix'],a['eq_q'][:,None]],1)
    log=np.log(d['fields']/eq[lay,None]);qcoef=log[:,:,2]@a['basis_q']
    co=np.concatenate([d['coeff'],qcoef],-1)
    scale=np.r_[a['coef_scale'],np.maximum(qcoef[fi].std((0,1)),1e-5)]
    target=(co[:,16:]/scale).reshape(len(lay),-1)
    return a,d,m,channels,sm,aw,obs,target,scale
def decode(pred,a,layout,scale):
    c=pred.reshape(len(layout),13,18)*scale
    ix=np.stack([a['eq_ix'][layout,None,k]*np.exp(c[...,k*6:(k+1)*6]@a['basis_ix'][k].T) for k in range(2)],2)
    q=a['eq_q'][layout,None]*np.exp(c[...,12:]@a['basis_q'].T);q*=4553/q.sum(-1,keepdims=True)
    return np.concatenate([ix,q[:,:,None]],2)
def metrics(pred,truth,ids,groups,layout,held,aw):
    e=100*np.linalg.norm(pred-truth,axis=-1)/np.linalg.norm(truth,axis=-1)
    ao=lambda q:100*(q@aw)/q.sum(-1)
    ae=abs(ao(pred[:,1:,2])-ao(truth[:,1:,2]));per=[]
    for i,cid in enumerate(ids):per.append(dict(id=str(cid),group=str(groups[i]),layout=int(layout[i]),current_percent=e[i,0].tolist(),future_percent=e[i,1:].mean(0).tolist(),future_hourly_percent=e[i,1:].tolist(),ao_mae_pp=float(ae[i].mean()),ao_hourly_pp=ae[i].tolist()))
    def aggregate(mask):
        return dict(cases=int(mask.sum()),current_percent=e[mask,0].mean(0).tolist(),future_percent=e[mask,1:].mean((0,1)).tolist(),ao_mae_pp=float(ae[mask].mean()),
            group_metrics={str(g):np.r_[e[mask&(groups==g),0].mean(0),e[mask&(groups==g),1:].mean((0,1)),ae[mask&(groups==g)].mean()].tolist() for g in sorted(set(groups[mask]))})
    return dict(all=aggregate(np.ones(len(ids),bool)),held=aggregate(layout==held) if np.any(layout==held) else None,other=aggregate(layout!=held) if np.any(layout!=held) else None,per_case=per,finite=bool(np.isfinite(pred).all()),positive=bool(np.all(pred>0)))
def physical_prediction(m,c,d,ii,scale,substep=.5):
    t=lambda x:torch.as_tensor(x,dtype=torch.float64)
    lay=torch.as_tensor(d['layout'][ii],dtype=torch.long);ix=m.inventory(t(c)*m.coef_scale,lay)
    with torch.no_grad():
        q,_,_,_=m.closure(ix,t(d['history'][ii,-1,10]),lay)
        future=m.forecast(ix,t(d['future_power'][ii]),t(d['future_interval_power'][ii]),lay,substep=substep)
        current=torch.cat([ix,q[:,None]],1)
    return np.concatenate([current[:,None].numpy(),future.numpy()],1)
def coeff_prediction(pred,a,layout,scale):
    eq=np.concatenate([a['eq_ix'],a['eq_q'][:,None]],1)[layout,None]
    z=np.log(pred/eq);co=np.concatenate([z[:,:,0]@a['basis_ix'][0],z[:,:,1]@a['basis_ix'][1],z[:,:,2]@a['basis_q']],-1)
    return (co/scale).reshape(len(layout),-1)
