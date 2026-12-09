"""Refit Ridge/direct GRU/shared-closure physical GRU+CfC on frozen 136 IDs."""
from common137 import *
import argparse,sys,traceback
sys.path.insert(0,str(H/'rep900_factorial113_sandbox/rep900_factorial113'))
from model_factorial113 import TimeCell

class Encoder(torch.nn.Module):
    def __init__(self,inputs,kind,outputs):
        super().__init__();self.cell=TimeCell(kind,inputs,64,48)
        self.head=torch.nn.Sequential(torch.nn.Linear(89,64),torch.nn.GELU(),torch.nn.Linear(64,outputs))
    def forward(self,x,b):
        h=x.new_zeros((len(x),64));dt=x.new_full((len(x),),.5)
        for j in range(17):h=self.cell(x[:,j],h,dt if j else dt*0)
        return self.head(torch.cat([h,b],-1))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--held',type=int,required=True);ap.add_argument('--scenario',default='ideal');ap.add_argument('--tag',default='current_q_3');args=ap.parse_args()
    h=args.held;s=args.scenario;tag=args.tag
    out=R/f'L{h}_{s}_{tag}';out.mkdir(exist_ok=True)
    dst=out/'networks137.json'
    if dst.exists():raise FileExistsError(dst)
    a,d,m,ch,sm,aw,obs,target,scale=setup(h,s,tag);fi=d['fit'];va=d['selection'];ev=d['evaluation'];lay=d['layout']
    begin=time.perf_counter();x=np.column_stack([d['base'],obs.reshape(len(lay),-1)]);xm=x[fi].mean(0);xs=np.maximum(x[fi].std(0),1e-7)
    A=(x[fi]-xm)/xs;ym=target[fi].mean(0);u,sv,v=np.linalg.svd(A,full_matrices=False);rhs=u.T@(target[fi]-ym);candidates=[]
    for alpha in (0.,1e-8,1e-7,1e-6,1e-5,1e-4,.001,.01,.1,1.,10.,100.):
        f=np.divide(1,sv,out=np.zeros_like(sv),where=sv>max(A.shape)*np.finfo(float).eps*sv[0]) if alpha==0 else sv/(sv*sv+alpha)
        w=v.T@(f[:,None]*rhs);yp=((x-xm)/xs)@w+ym;loss=float(np.mean((yp[va]-target[va])**2));candidates.append((loss,alpha,yp,w))
    loss,alpha,yp,w=min(candidates,key=lambda z:z[0]);offline=time.perf_counter()-begin
    pred=decode(yp[ev],a,lay[ev],scale)
    result=dict(state='running',held=h,scenario=s,tag=tag,channels=ch,protocol_sha256=sha(R/'protocol137.md'),model_sha256=sha(R/'model137.py'),
        network_source_sha256=sha(__file__),fit_ids=d['ids'][fi].tolist(),selection_ids=d['ids'][va].tolist(),evaluation_ids=d['ids'][ev].tolist(),test_used=False,N06_N07_used=False,models={})
    t0=time.perf_counter()
    for ii in ev:
        xx=np.r_[d['base'][ii],obs[ii].ravel()];decode((((xx-xm)/xs)@w+ym)[None],a,lay[ii:ii+1],scale)
    result['models']['ridge']=dict(alpha=alpha,selection_mse=loss,offline_seconds=offline,online_seconds_per_case=(time.perf_counter()-t0)/len(ev),
        evaluation=metrics(pred,d['fields'][ev,16:],d['ids'][ev],d['group'][ev],lay[ev],h,aw))
    np.savez_compressed(out/'ridge137.npz',mean=xm,scale=xs,weight=w,intercept=ym)
    # Initial-state Ridge is an independent fit-only initializer for nonlinear 4D-Var.
    yinit=d['coeff'][:,0]/a['coef_scale'];mi=yinit[fi].mean(0)
    iw=v.T@((sv/(sv*sv+1))[:,None]*(u.T@(yinit[fi]-mi)))
    np.savez_compressed(out/'initial_guess137.npz',mean=xm,scale=xs,weight=iw,intercept=mi)
    times=np.broadcast_to(np.linspace(-8,0,17),(len(lay),17));dt=np.broadcast_to(np.r_[0,np.full(16,.5)],times.shape)
    hist=np.concatenate([obs,d['history'][:,:,9:10]-a['eq_boron'][lay,None,None],d['history'][:,:,10:11],times[:,:,None],dt[:,:,None]],-1)
    hm=hist[fi].mean((0,1));hs=np.maximum(hist[fi].std((0,1)),1e-7)
    ctx=np.column_stack([d['future_power'],d['future_interval_power'],a['context'][lay]]);bm=ctx[fi].mean(0);bs=np.maximum(ctx[fi].std(0),1e-7)
    tx=torch.tensor((hist-hm)/hs,dtype=torch.float32);tb=torch.tensor((ctx-bm)/bs,dtype=torch.float32)
    ycurrent=torch.tensor(d['coeff'][:,16]/a['coef_scale'],dtype=torch.float32);ydirect=torch.tensor(target,dtype=torch.float32)
    for kind,physical in [('gru',False),('gru',True),('cfc',True)]:
        for seed in (13711,13729,13747):
            name=f'{kind}_{"physics" if physical else "direct"}_{seed}'
            save(out/'status137.json',dict(state='training',model=name,held=h,scenario=s,tag=tag))
            start=time.perf_counter();torch.manual_seed(seed);net=Encoder(tx.shape[-1],kind,12 if physical else 234);opt=torch.optim.AdamW(net.parameters(),lr=.003)
            yy=ycurrent if physical else ydirect;best=None;logs=[]
            for epoch in range(1,301):
                net.train();opt.zero_grad();fl=(net(tx[fi],tb[fi])-yy[fi]).square().mean();fl.backward()
                assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();net.eval()
                with torch.no_grad():vl=float((net(tx[va],tb[va])-yy[va]).square().mean())
                logs.append([epoch,float(fl.detach()),vl])
                if best is None or vl<best[0]:best=(vl,epoch,{k:v.detach().clone() for k,v in net.state_dict().items()})
            last_weights={k:v.detach().clone() for k,v in net.state_dict().items()}
            net.load_state_dict(best[2]);offline=time.perf_counter()-start
            torch.save(dict(weights=best[2],last_weights=last_weights,optimizer=opt.state_dict(),best_epoch=best[1],seed=seed,history_mean=hm,history_scale=hs,context_mean=bm,context_scale=bs,fit_ids=d['ids'][fi].tolist()),out/f'{name}.pt')
            with torch.no_grad():yp=net(tx[ev],tb[ev]).numpy()
            pred=physical_prediction(m,yp,d,ev,scale) if physical else decode(yp,a,lay[ev],scale)
            t0=time.perf_counter()
            for ii in ev:
                xone=torch.tensor((hist[ii:ii+1]-hm)/hs,dtype=torch.float32);bone=torch.tensor((ctx[ii:ii+1]-bm)/bs,dtype=torch.float32)
                with torch.no_grad():one=net(xone,bone).numpy()
                physical_prediction(m,one,d,np.array([ii]),scale) if physical else decode(one,a,lay[ii:ii+1],scale)
            online=(time.perf_counter()-t0)/len(ev)
            result['models'][name]=dict(best_epoch=best[1],selection_mse=best[0],offline_seconds=offline,online_seconds_per_case=online,
                parameter_count=sum(p.numel() for p in net.parameters()),training_log=logs,checkpoint_sha256=sha(out/f'{name}.pt'),
                evaluation=metrics(pred,d['fields'][ev,16:],d['ids'][ev],d['group'][ev],lay[ev],h,aw))
            save(dst,result);print(json.dumps(dict(held=h,scenario=s,tag=tag,model=name,seconds=offline,held_metrics=result['models'][name]['evaluation']['held'])),flush=True)
    result['state']='completed';save(dst,result);save(out/'status137.json',dict(state='completed',models=len(result['models'])))
if __name__=='__main__':
    try:main()
    except BaseException as e:
        save(R/f'network_failure137_{time.time_ns()}.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
