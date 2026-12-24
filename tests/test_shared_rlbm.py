import pytest
import torch
from tensorlbm import d2q9,d3q19,d3q27,solver,solver3d


@pytest.mark.parametrize("lat,macro,eq,collide,shape",[
    (d2q9,d2q9.macroscopic,d2q9.equilibrium,solver.collide_rlbm,(3,5)),
    (d3q19,d3q19.macroscopic3d,d3q19.equilibrium3d,solver3d.collide_rlbm3d,(2,3,5)),
    (d3q27,d3q27.macroscopic27,d3q27.equilibrium27,d3q27.collide_rlbm27,(2,3,5)),
])
@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
def test_projection(lat,macro,eq,collide,shape,dtype):
    f = (torch.rand((len(lat.C),*shape),generator=torch.Generator().manual_seed(43),dtype=dtype)+0.1).requires_grad_()
    tau = torch.tensor(0.8,dtype=dtype,requires_grad=True)
    c = lat.C.to(dtype)
    w = lat.W.to(dtype)
    feq = eq(*macro(f))
    pi = torch.einsum("qa,qb,q...->ab...",c,c,f-feq)
    h = torch.einsum("qa,qb->qab",c,c)-torch.eye(c.shape[1],dtype=dtype)/3
    expected = feq+(1-1/tau)*4.5*w.view((-1,)+(1,)*len(shape))*torch.einsum("qab,ab...->q...",h,pi)
    actual = collide(f,tau)
    tol = 5e-6 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(actual,expected,rtol=tol,atol=tol)
    a = torch.autograd.grad(actual.square().sum(),(f,tau))
    b = torch.autograd.grad(expected.square().sum(),(f,tau))
    for got,want in zip(a,b):
        torch.testing.assert_close(got,want,rtol=tol,atol=tol)
