"""Shared instantaneous closure + positive local iodine/xenon dynamics.

The closure is an explicitly labelled fit-only approximation to DONJON.
No observations or truth files are opened by the forecast module.
"""
import torch
from torch import nn

def features(c,p,context):
    z=torch.cat([c,p[...,None]-1],-1)
    ix=torch.triu_indices(z.shape[-1],z.shape[-1],device=z.device)
    return torch.cat([z,z[...,ix[0]]*z[...,ix[1]],context[...,None]*z,context[...,None]**2*z],-1)

def step(ix,source,capture,lam,seconds):
    """Stable exact constant-rate I/X step, checked against physics80."""
    a=lam[...,0,None]+capture[...,0,:];b=lam[...,1,None]+capture[...,1,:]
    t=torch.as_tensor(seconds,dtype=ix.dtype,device=ix.device)
    ea=torch.exp(-a*t);eb=torch.exp(-b*t)
    f=-torch.expm1(-b*t)/b
    v=abs(b-a)*t;small=v<1e-5;safe=torch.where(small,torch.ones_like(v),v)
    phi=torch.where(small,1-v/2+v*v/6-v**3/24,-torch.expm1(-v)/safe)
    g=t*torch.exp(-torch.minimum(a,b)*t)*phi
    ieq=source[...,0,:]/a
    i=ix[...,0,:]*ea+source[...,0,:]*(-torch.expm1(-a*t)/a)
    x=ix[...,1,:]*eb+(source[...,1,:]+lam[...,0,None]*ieq)*f+lam[...,0,None]*(ix[...,0,:]-ieq)*g
    return torch.stack([i,x],-2)

class Physics137(nn.Module):
    def __init__(self,art):
        super().__init__()
        for k,v in art.items():
            if k in ('eq_ix','eq_q','eq_source','eq_capture','lam','eq_boron','basis_ix','basis_q','basis_rate','coef_scale','context','closure_w'):
                self.register_buffer(k,torch.as_tensor(v,dtype=torch.float64))
    def encode(self,ix,layout):
        z=torch.log(ix/self.eq_ix[layout]);return torch.cat([z[...,i,:]@self.basis_ix[i] for i in range(2)],-1)
    def inventory(self,c,layout):
        return self.eq_ix[layout]*torch.stack([torch.exp(c[...,i*6:(i+1)*6]@self.basis_ix[i].T) for i in range(2)],-2)
    def closure(self,ix,p,layout):
        c=self.encode(ix,layout)/self.coef_scale
        f=features(c,p,self.context[layout]);z=f@self.closure_w
        logq=z[...,:6]@self.basis_q.T
        q=self.eq_q[layout]*torch.exp(logq.clamp(-3,3));q=q*(4553/q.sum(-1,keepdim=True))
        delta=torch.stack([z[...,6+i*6:12+i*6]@self.basis_rate[i].T for i in range(4)],-2)
        scale=p[...,None,None]*(q/self.eq_q[layout])[...,None,:]
        rate=torch.cat([self.eq_source[layout],self.eq_capture[layout]],-2)*scale*torch.exp(delta.clamp(-3,3))
        return q,rate[...,:2,:],rate[...,2:,:],self.eq_boron[layout]+z[...,-1]
    def advance(self,ix,p0,p1,layout,h):
        pm=(p0+p1)/2
        _,s,c,_=self.closure(ix,p0,layout)
        mid=step(ix,s,c,self.lam[layout],h*1800)
        _,s,c,_=self.closure(mid,pm,layout)
        return step(ix,s,c,self.lam[layout],h*3600)
    def history(self,initial,power,layout,substep=.5):
        ix=self.inventory(initial,layout);inventories=[ix];q,s,c,bor=self.closure(ix,power[...,0],layout)
        qs=[q];bs=[bor]
        count=round(.5/substep)
        for j in range(16):
            for k in range(count):
                p0=power[...,j]+(power[...,j+1]-power[...,j])*k/count
                p1=power[...,j]+(power[...,j+1]-power[...,j])*(k+1)/count
                ix=self.advance(ix,p0,p1,layout,substep)
            q,_,_,bor=self.closure(ix,power[...,j+1],layout);inventories.append(ix);qs.append(q);bs.append(bor)
        return torch.stack(inventories,-3),torch.stack(qs,-2),torch.stack(bs,-1)
    def forecast(self,ix,p,ip,layout,substep=.5):
        out=[];count=round(1/substep)
        for j in range(12):
            pp=ip[...,j]
            for _ in range(count):ix=self.advance(ix,pp,pp,layout,substep)
            q,_,_,_=self.closure(ix,p[...,j],layout)
            out.append(torch.cat([ix,q[...,None,:]],-2))
        return torch.stack(out,-3)
