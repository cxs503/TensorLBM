import torch
from tensorlbm.d2q9 import equilibrium
from tensorlbm.solver import stream
from tensorlbm.boundary.boundaries import bounce_back_cells
from tensorlbm.color_gradient_two_pdf import (
    advance_two_pdf, advance_tagged_two_pdf, colorgradient_two_pdf_step,
)


def test_tagged_two_pdf_real_step():
    rho = torch.ones((8,10),dtype=torch.float64)
    zero = torch.zeros_like(rho)
    f = equilibrium(rho,zero,zero)
    g = equilibrium(rho*.5,zero,zero)
    tag = torch.zeros_like(f)
    tag[:,3:5,4:6] = f[:,3:5,4:6]
    mass = tag.sum()
    wall = torch.zeros_like(rho,dtype=torch.bool)
    wall[-1] = True
    def collision(a,b):
        return colorgradient_two_pdf_step(a,b,A=.001,beta=.1,gy=1e-5,solid_mask=wall)
    def boundary(a):
        return bounce_back_cells(a,wall)
    for _ in range(5):
        expected = advance_two_pdf(f,g,collision=collision,streaming=stream,boundary=boundary)
        f,g,tag = advance_tagged_two_pdf(f,g,tag,collision=collision,streaming=stream,boundary=boundary)
        torch.testing.assert_close(f,expected[0],rtol=0,atol=0)
        torch.testing.assert_close(g,expected[1],rtol=0,atol=0)
        torch.testing.assert_close(tag.sum(),mass,rtol=1e-12,atol=1e-12)
        assert (tag>=0).all() and (tag<=f).all()
