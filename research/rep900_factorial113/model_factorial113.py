"""Four isolated same-input variants of the 99-series forecast architecture.

This module does not load real trajectories or train; the research driver must
fit all representations on the manifest's fit IDs and enforce physical gating.
The CfC cell is the project-pinned author implementation, Apache-2.0 licensed.
"""
from pathlib import Path
import hashlib
import importlib.util
import torch
from torch import nn
from physics80 import frozen_rate_step

_HASH = 'e9fa86c12e64634f52071dda841610462986168d13377442e47b926c2407651c'

def _cfc_class():
    path = Path(__file__).parent / 'vendor' / 'cfc_cell.py'
    if hashlib.sha256(path.read_bytes()).hexdigest() != _HASH:
        raise RuntimeError('Pinned author CfC implementation failed SHA-256 check')
    spec = importlib.util.spec_from_file_location('factorial113_cfc_cell', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.CfCCell

class TimeCell(nn.Module):
    """GRU and author CfC receive the same features, including elapsed dt."""
    def __init__(self, kind, inputs, hidden, cfc_width=48):
        super().__init__()
        if kind not in ('gru','cfc'):
            raise ValueError('kind must be gru or cfc')
        self.kind = kind
        self.cell = (nn.GRUCell(inputs, hidden) if kind == 'gru' else
                     _cfc_class()(inputs, hidden, mode='default',
                                  backbone_activation='lecun_tanh',
                                  backbone_units=cfc_width, backbone_layers=1,
                                  backbone_dropout=0.0))

    def forward(self, x, h, dt_h):
        if self.kind == 'gru':
            return self.cell(x, h)
        return self.cell(x, h, dt_h[:,None])[1]

class FactorialForecast(nn.Module):
    """Construct with per-fold train-only POD/artifacts and explicit controls.

    Inputs: 17 historical observations [nine sensor responses, boron ppm,
    total P/P_nom] + times in hours; known future point and interval powers.
    No true future field, rates or future boron are forward inputs.
    """
    def __init__(self, d, artifacts, temporal='gru', physical=True, rank=12,
                 hidden=64, cfc_width=48):
        super().__init__()
        self.temporal = temporal
        self.physical = bool(physical)
        self.rank, self.hidden = int(rank), int(hidden)
        self.n = int(d['eq_ix'].shape[-1])
        for key in ('eq_ix','eq_q','eq_source','eq_capture','lam','eq_boron','sensor_matrix'):
            self.register_buffer(key, torch.as_tensor(d[key], dtype=torch.float64))
        for key in ('basis_ix','basis_q','basis_rate','context'):
            self.register_buffer(key, torch.as_tensor(artifacts[key], dtype=torch.float32))
        if self.basis_ix.shape != (2*self.n, self.rank) or self.basis_q.shape != (self.n, self.rank):
            raise ValueError('Wrong fit-only POD dimensions')
        if self.basis_rate.shape != (4,self.n,self.rank):
            raise ValueError('Expected four separately fit-only rate bases (4,N,rank)')
        if self.sensor_matrix.shape != (9,self.n):
            raise ValueError('Expected nine measured response operators')
        self.history_cell = TimeCell(temporal, 13, hidden, cfc_width)
        self.advance = TimeCell(temporal, 2*rank+2, hidden, cfc_width)
        self.initial = nn.Sequential(nn.Linear(hidden+2*rank, hidden), nn.GELU(), nn.Linear(hidden,rank))
        feat = hidden+2*rank+rank+1
        self.q_head = nn.Sequential(nn.Linear(feat,hidden),nn.GELU(),nn.Linear(hidden,rank))
        # Both options have the same power/rate heads. Direct state evolution
        # needs an additional increment head, which is counted and disclosed.
        self.rate_head = nn.Sequential(nn.Linear(feat,hidden),nn.GELU(),nn.Linear(hidden,4*rank))
        self.increment = (None if physical else
            nn.Sequential(nn.Linear(feat,hidden),nn.GELU(),nn.Linear(hidden,rank)))
        heads=[self.initial[-1],self.q_head[-1],self.rate_head[-1]]
        if self.increment is not None: heads.append(self.increment[-1])
        for layer in heads:
            nn.init.zeros_(layer.bias); nn.init.normal_(layer.weight,std=.001)

    def scaled_history(self,hist,layout):
        q0 = self.eq_q[layout]
        ref = q0 @ self.sensor_matrix.T
        if torch.any(ref <= 0):
            raise ValueError('Sensor equilibrium reference must be positive')
        sensor = ((hist[:,:,:9].double()/ref[:,None,:])-1.)/.1
        bor = (hist[:,:,9].double()-self.eq_boron[layout,None])/1000.
        return torch.cat((sensor,bor[:,:,None],hist[:,:,10,None].double()),-1).float()

    def z_state(self,state,ix0):
        return (state/ix0).clamp_min(1e-25).log().flatten(1).float() @ self.basis_ix

    def q(self,state,ix0,q0,h,ctx,p):
        feat = torch.cat((h,ctx,self.z_state(state,ix0),p[:,None]),1)
        raw = (self.q_head(feat) @ self.basis_q.T).double().clamp(-3.,3.)
        q = q0 * raw.exp()
        return q*(self.n/q.sum(-1,keepdim=True))

    def forward(self,hist,hist_time,future_power,interval_power,future_time,layout,return_aux=False):
        layout=layout.long(); b=hist.shape[0]
        if hist.shape[1:] != (17,11) or hist_time.shape != (b,17):
            raise ValueError('Expected Bx17x11 historical input and Bx17 times')
        if future_power.shape != interval_power.shape or future_power.shape != future_time.shape:
            raise ValueError('future operations and timestamps must match')
        if torch.any(hist_time[:,1:] < hist_time[:,:-1]):
            raise ValueError('History times must be nondecreasing')
        dt_hist = torch.cat((hist_time.new_zeros((b,1)),hist_time[:,1:]-hist_time[:,:-1]),1)
        hh=self.scaled_history(hist,layout)
        x=torch.cat((hh,(hist_time/12.)[:,:,None],(dt_hist/12.)[:,:,None]),-1)
        h=hist.new_zeros((b,self.hidden))
        for t in range(17): h=self.history_cell(x[:,t],h,dt_hist[:,t])
        ix0=self.eq_ix[layout]; q0=self.eq_q[layout];ctx=self.context[layout]
        logix=(self.initial(torch.cat((h,ctx),1)) @ self.basis_ix.T).reshape(b,2,self.n).double().clamp(-2.,2.)
        state=ix0*logix.exp()
        current=torch.cat((state,self.q(state,ix0,q0,h,ctx,hist[:,-1,10])[:,None]),1)
        out=[];rates=[];previous=future_time.new_zeros(b)
        for j in range(future_power.shape[1]):
            dt=future_time[:,j]-previous;previous=future_time[:,j]
            if torch.any(dt <= 0): raise ValueError('Future time must strictly increase')
            p=interval_power[:,j]
            h=self.advance(torch.cat((ctx,p[:,None],(dt/12.)[:,None]),1),h,dt)
            q=self.q(state,ix0,q0,h,ctx,p)
            feature=torch.cat((h,ctx,self.z_state(state,ix0),p[:,None]),1)
            coeff=self.rate_head(feature).reshape(b,4,self.rank)
            delta=torch.einsum('bkr,knr->bkn',coeff,self.basis_rate).double().clamp(-2.,2.)
            scale=p.double()[:,None,None]*(q/q0)[:,None,:]
            source=self.eq_source[layout]*scale*delta[:,:2].exp()
            capture=self.eq_capture[layout]*scale*delta[:,2:].exp()
            rates.append(torch.cat((source,capture),1))
            if self.physical:
                state=frozen_rate_step(state,source,capture,self.lam[layout],dt.double()*3600.)
            else:
                # A learned logarithmic local state increment, not the nuclide
                # law. Rate head remains present for the same rate supervision.
                c=self.increment(feature)
                delta=(c @ self.basis_ix.T).reshape(b,2,self.n).double().clamp(-2.,2.)
                state=state*(delta*dt.double()[:,None,None]).clamp(-2.,2.).exp()
            q_end=self.q(state,ix0,q0,h,ctx,future_power[:,j])
            out.append(torch.cat((state,q_end[:,None]),1))
        result=(torch.stack(out,1),current)
        return (*result,torch.stack(rates,1)) if return_aux else result

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
