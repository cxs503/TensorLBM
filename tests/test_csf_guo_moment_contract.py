"""Independent moment and complete BGK impulse contract for CSF Guo source."""
import pytest
import torch
from tensorlbm.csf_force_model import guo_force_term

@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("tau", [.65, .8, 1.1])
def test_csf_guo_moment_and_collision_contract(dtype, tau):
    c = torch.tensor([[0,0],[1,0],[0,1],[-1,0],[0,-1],[1,1],[-1,1],[-1,-1],[1,-1]], dtype=dtype)
    w = torch.tensor([4/9]+[1/9]*4+[1/36]*4,dtype=dtype)[:,None,None]
    u = torch.tensor([[0.,0.025,-.031,.018],[-.02,.037,.01,-.01],[.04,-.04,.021,0.]],dtype=dtype)
    v = torch.flip(u,[1])*.7
    fx = torch.tensor([[2e-4,0.,-1e-4,1e-4],[0.,2e-4,-2e-4,0.],[1e-4,-1e-4,0.,0.]],dtype=dtype)
    fy = torch.flip(fx,[1])*(-.75)
    rho = torch.linspace(.8,1.4,12,dtype=dtype).reshape(3,4)
    U,F=torch.stack((u,v)),torch.stack((fx,fy))
    raw=U-F/(2*rho)
    def eq(vel):
        cu=torch.einsum('qi,iyx->qyx',c,vel)
        return w*rho*(1+3*cu+4.5*cu.square()-1.5*vel.square().sum(0))
    f=eq(raw)
    S=guo_force_term(f,u,v,fx,fy,tau)
    p=1-.5/tau
    target=p*(torch.einsum('iyx,jyx->ijyx',U,F)+torch.einsum('iyx,jyx->ijyx',F,U))
    m0=S.sum(0)
    m1=torch.einsum('qi,qyx->iyx',c,S)
    m2=torch.einsum('qi,qj,qyx->ijyx',c,c,S)
    post=f+(eq(U)-f)/tau+S
    delta=torch.einsum('qi,qyx->iyx',c,post-f)
    tol=1e-13 if dtype==torch.float64 else 2e-7
    moment_tol=1e-13 if dtype==torch.float64 else 1e-10
    assert max(m0.abs().max().item(),(m1-p*F).abs().max().item(),(m2-target).abs().max().item()) < moment_tol
    assert (delta-F).abs().max().item() < tol
    assert (post.sum(0)-f.sum(0)).abs().max().item() < tol
    cu=torch.einsum('qi,iyx->qyx',c,U)
    cf=torch.einsum('qi,iyx->qyx',c,F)
    old=p*w*(3*cf+4.5*cu*cf-1.5*(U*F).sum(0))
    old_m2=torch.einsum('qi,qj,qyx->ijyx',c,c,old)
    assert (old_m2-target).abs().max().item()>1e-7
    assert (old_m2-target/2).abs().max().item()<moment_tol
