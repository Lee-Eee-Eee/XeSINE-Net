"""Native-response reduced physical closure, with the same I/X memory cell.

Every layout has its own qualified R3 response. No dynamic evaluation labels
are used in these coefficients. Inventory response is first-order in log
coordinates; the central +/- curvature is retained as a diagnostic only.
"""
from model137 import Physics137
import torch

class NativePhysics138(Physics137):
    def __init__(self,art,response):
        super().__init__(art)
        for k in ('base_q','base_rate','base_boron','jacobian','load_coefficients'):
            self.register_buffer('native_'+k,torch.as_tensor(response[k],dtype=torch.float64))
    def closure(self,ix,p,layout):
        c=self.encode(ix,layout)/self.coef_scale
        delta=torch.einsum('...r,...rn->...n',c,self.native_jacobian[layout])
        dp=p-1
        delta=delta+dp[...,None]*self.native_load_coefficients[layout,0]+dp[...,None]**2*self.native_load_coefficients[layout,1]
        q=self.native_base_q[layout]*torch.exp(delta[...,:4553].clamp(-3,3));q=q*(4553/q.sum(-1,keepdim=True))
        rates=self.native_base_rate[layout]*torch.exp(delta[...,4553:-1].reshape(*ix.shape[:-2],4,4553).clamp(-3,3))
        return q,rates[...,:2,:],rates[...,2:,:],self.native_base_boron[layout]+delta[...,-1]
