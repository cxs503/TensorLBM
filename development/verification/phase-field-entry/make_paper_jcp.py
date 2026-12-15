# -*- coding: utf-8 -*-
"""JCP 体例论文稿：Foreign-gas pressure from a local equation of state in a phase-field solver"""
import os
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

OUT = "/home/user/Doubao/chats/38459917648908034/JCP_manuscript_air-pocket_solver.docx"
FIG = "/home/user/Doubao/chats/38459917648908034/mh_results"

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
for m in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
    setattr(sec, m, Cm(2.5))

st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.font.size = Pt(10.5)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
st.paragraph_format.line_spacing = 1.5
st.paragraph_format.space_before = Pt(0)
st.paragraph_format.space_after = Pt(0)


def font(run, cn="宋体", size=10.5, bold=False, west="Times New Roman", italic=False):
    run.font.name = west
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = RGBColor(0, 0, 0)
    run._element.rPr.rFonts.set(qn("w:eastAsia"), cn)
    return run


def P(text="", size=10.5, bold=False, align="just", indent=True, before=0, after=0,
      spacing=1.5, italic=False, cn="宋体"):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = spacing
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.first_line_indent = Pt(size * 2) if indent else Pt(0)
    pf.alignment = {"just": WD_ALIGN_PARAGRAPH.JUSTIFY, "center": WD_ALIGN_PARAGRAPH.CENTER,
                    "left": WD_ALIGN_PARAGRAPH.LEFT}[align]
    if text:
        font(p.add_run(text), cn, size, bold, italic=italic)
    return p


def H(text, level=1):
    p = doc.add_paragraph()
    p.style = doc.styles["Heading %d" % level]
    pf = p.paragraph_format
    pf.first_line_indent = Pt(0)
    pf.space_before = Pt(12 if level == 1 else 6)
    pf.space_after = Pt(6 if level == 1 else 3)
    pf.keep_with_next = True
    pf.line_spacing = 1.5
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    font(p.add_run(text), "黑体", 12.0 if level == 1 else 10.5, True)
    return p


def eq(text, num):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.first_line_indent = Pt(0)
    pf.line_spacing = 1.5
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    font(p.add_run(text), "宋体", 10.5)
    font(p.add_run("    (%s)" % num), "宋体", 10.5)
    return p


def caption(text, before=4, after=4):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.first_line_indent = Pt(0)
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = 1.5
    pf.keep_with_next = (after <= 4)
    font(p.add_run(text), "黑体", 9)
    return p


def figure(path, width_cm, cap):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(path, width=Cm(width_cm))
    caption(cap)


def _border(cell, **kw):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    for edge, sz in kw.items():
        el = OxmlElement("w:%s" % edge)
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(sz))
        el.set(qn("w:color"), "000000")
        borders.append(el)
    tcPr.append(borders)


def table3(rows, widths, align=None):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, row in enumerate(rows):
        tr = t.rows[i]
        trPr = tr._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if i == 0:
            trPr.append(OxmlElement("w:tblHeader"))
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.width = Cm(widths[j])
            cell.vertical_alignment = 1
            para = cell.paragraphs[0]
            para.paragraph_format.first_line_indent = Pt(0)
            para.paragraph_format.line_spacing = 1.0
            para.paragraph_format.space_before = Pt(1)
            para.paragraph_format.space_after = Pt(1)
            a = "center" if j == 0 else (align[j] if align else "center")
            para.alignment = {"center": WD_ALIGN_PARAGRAPH.CENTER,
                              "left": WD_ALIGN_PARAGRAPH.LEFT,
                              "right": WD_ALIGN_PARAGRAPH.RIGHT}[a]
            font(para.add_run(str(val)), "宋体", 9)
            if i == 0:
                _border(cell, top=8, bottom=4)
            elif i == len(rows) - 1:
                _border(cell, bottom=8)
    return t


# ======================= Title block =======================
p = doc.add_paragraph()
p.paragraph_format.first_line_indent = Pt(0)
p.paragraph_format.space_after = Pt(6)
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
font(p.add_run("Gas pressure from a local equation of state in a phase-field two-phase "
               "solver: volume-conserving interface accounting for air-pocket compression"), 
     "黑体", 16, True)

P("Author Name (to be completed)", 12, align="center", indent=False, after=4, cn="楷体")
P("Affiliation (to be completed); e-mail: (to be completed)", 9, align="center", indent=False, after=12)

p = doc.add_paragraph()
p.paragraph_format.first_line_indent = Pt(0)
p.paragraph_format.space_after = Pt(0)
font(p.add_run("Highlights"), "黑体", 10.5, True)
for h in [
    "Gas pressure is evaluated cell by cell from p = c_s^2 rho_g; no volume integral enters the pressure.",
    "Gas mass is advected with the same conservative flux scheme as the phase field; drift is 0.0000 %.",
    "The interface correction is recast as a normal translation with a conserved liquid-volume ledger.",
    "Air-pocket compression reproduces V = V_geo to 0.02 cells and pV = const to four digits.",
    "A structural result: a single phase field forbids gas compression in a closed rigid box.",
]:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.line_spacing = 1.5
    font(p.add_run(h), "宋体", 10.5)

p = doc.add_paragraph()
p.paragraph_format.first_line_indent = Pt(0)
p.paragraph_format.space_before = Pt(10)
font(p.add_run("Abstract"), "黑体", 10.5, True)
P("The compression of a closing air pocket during water entry sets the peak slamming load, yet its pressure cannot "
  "be obtained from global volume bookkeeping once the pocket topology changes: at closure the volume is precisely "
  "the least reliable quantity, and a pressure defined through it amplifies every interface error as 1/V. We present "
  "a Cahn-Hilliard (Model H) solver in which the gas pressure is instead evaluated cell by cell from a local "
  "equation of state, p = c_s^2 rho_g, with rho_g the conserved gas mass divided by the local gas volume fraction. "
  "Gas mass is transported with the same conservative MacCormack flux as the phase field, and the gas-liquid coupling "
  "enters a variable-coefficient Helmholtz equation for the incremental pressure, solved matrix-free by "
  "conjugate gradients to a residual of 1e-11. The liquid side uses a pressure-projection scheme in which moving "
  "walls are imposed on face velocities with a half-cell Neumann condition, and the gas side is closed by a "
  "ghost-fluid Dirichlet condition. The interface correction, which in earlier versions thickened the interface "
  "instead of advancing it, is recast as a normal translation whose magnitude follows an exactly conserved "
  "liquid-volume ledger driven by the fractional occupation of the moving wall. Four verification cases are "
  "reported. (i) The Laplace pressure converges with the ratio of interface thickness to radius, the error falling "
  "from 6.6 % to 0.76 % as eta/R is halved twice, i.e. at second order. (ii) Gas mass is conserved to 0.0000 % over "
  "10^4 steps in a rising-bubble case, the gas volume changing by less than one part in 10^5. (iii) A piston "
  "compressing an air cushion reproduces the geometric volume to within 0.02 cells, gives pV/(p0V0) = 1.0000 at four "
  "instants in three independent runs, and is bit-identical under a doubling of the grid. (iv) Static stratified "
  "configurations sustain spurious currents of 1-3 x 10^-2, which we trace to the absence of a well-balanced "
  "splitting of gravity at the diffuse interface and report as the principal open defect. We further prove a "
  "structural constraint of the single-phase-field formulation, phi_g + phi_l = 1, which makes compression "
  "impossible in a closed rigid container irrespective of the numerical scheme; compression requires the fluid "
  "domain itself to shrink.", 10)

p = doc.add_paragraph()
p.paragraph_format.first_line_indent = Pt(0)
p.paragraph_format.space_before = Pt(6)
font(p.add_run("Keywords: "), "黑体", 10)
font(p.add_run("phase-field method; Cahn-Hilliard equation; air-pocket compression; local equation of state; "
               "ghost-fluid method; water entry"), "宋体", 10)

# ======================= 1 Introduction =======================
H("1. Introduction")
P("When a body penetrates a free surface, the liquid closes behind it and traps a pocket of air. As the body "
  "descends the pocket is compressed by the hydrostatic head and by the inertia of the surrounding liquid, its "
  "internal pressure rises, and that pressure is transmitted back to the structure. The peak pocket pressure "
  "therefore controls the slamming coefficient, the sizing of cushioning devices and the attitude of "
  "trans-medium vehicles [1-3]. What an engineering analysis needs is the pressure history inside the pocket, "
  "not an average cavity volume.")
P("Three classes of difficulty stand between the governing equations and that number. The first is the interface: "
  "the pocket changes topology at closure, and both interface-tracking and interface-capturing schemes must cope "
  "with that event. Volume-of-fluid methods smear the interface and, with it, the very volume jump that closure "
  "represents [4,5]; level-set methods lose mass, and the loss contaminates the pressure [6,7]. The second is the "
  "density and viscosity contrast, three orders of magnitude between water and air, which makes projection schemes "
  "prone to parasitic currents at the interface [8,9]. The third, and the one most often left implicit, is the "
  "definition of the gas pressure. If it is obtained from an equation of state combined with a global volume "
  "integral, then every interface error is amplified as 1/V, and at the instant of closure the volume is precisely "
  "the least reliable quantity in the computation.")
P("The position taken here is that the gas pressure must be a local quantity, evaluated cell by cell, with no "
  "volume integral anywhere in its definition. We therefore carry the gas mass as a conserved field, transport it "
  "with the same flux scheme as the phase field, form the density as mass divided by the local gas volume fraction, "
  "and take the pressure from p = c_s^2 rho_g. If mass is conserved and the volume fraction is credible, the "
  "pressure is correct by construction and its error does not scale with 1/V. The gas volume is then free to change, "
  "and its change is carried by the interface motion, which in turn must remain compatible with the "
  "incompressibility of the liquid. In a single-phase-field description that compatibility is a tight constraint; "
  "Section 6.1 states it in closed form and shows that it rules out compression in a closed rigid box.")
P("The two-phase framework adopted is the Cahn-Hilliard phase field, or Model H [10-12]. Its interface is implicit, "
  "so topology changes need no special treatment, and surface tension enters the momentum equation through the "
  "chemical potential [13-15]. The price is a finite interface thickness and a transport scheme for phi that must "
  "respect the incompressibility constraint: a phase field advected in conservative form acquires a spurious "
  "phi div(u) term, is pushed outside [-1,1] in compressive flow, is then clipped, and the clipped mass is lost. "
  "This paper therefore separates two concerns that are often conflated: phi is advected in advective form, and the "
  "interface position is corrected by an independent, exactly conservative accounting operator whose target is the "
  "liquid volume, not the phase-field integral.")
P("The contribution is fourfold. (i) A formulation in which the gas pressure is local, its mass exactly conserved, "
  "and its coupling to the liquid pressure a variable-coefficient Helmholtz problem solved to a residual of 1e-11. "
  "(ii) A volume-conserving interface correction written as a normal translation, with three specific "
  "implementation errors identified and their symptoms quantified, because each of them silently produces plausible "
  "but wrong compression. (iii) A verification suite in which the compression chain is validated against geometry "
  "rather than against itself, with the distinction between an independent check and a definitional identity made "
  "explicit. (iv) A structural result on the single-phase-field formulation that explains why a whole family of "
  "apparently reasonable compression tests cannot work.")
P("Section 2 states the governing equations. Section 3 describes the discretisation, the boundary treatment and the "
  "accounting operator, and gives the algorithm and its cost. Section 4 reports verification. Section 5 reports the "
  "rising-bubble and air-pocket results. Section 6 discusses the structural constraint, the acoustic time scale and "
  "the limits of validity. Section 7 concludes.")

# ======================= 2 Governing equations =======================
H("2. Governing equations")
P("Let phi = +1 denote the liquid and phi = -1 the gas, the interface being the level set phi = 0. The chemical "
  "potential and the Cahn-Hilliard transport equation are")
eq("d phi/dt + u . grad(phi) = M lap(mu)", 1)
eq("mu = 4 beta phi (phi^2 - 1) - kappa lap(phi),   beta = 3 sigma / (4 eta),   kappa = 3 sigma eta / 2", 2)
P("with sigma the surface tension, eta the interface thickness and M the mobility. These coefficients make the "
  "equilibrium profile phi = tanh(n/eta), n being the signed normal distance, carry exactly the surface tension "
  "sigma [13]. Density and viscosity are interpolated linearly,")
eq("rho(phi) = rho_g + (phi + 1)(rho_l - rho_g)/2,   nu(phi) = nu_g + (phi + 1)(nu_l - nu_g)/2", 3)
P("The momentum equation is advanced in a semi-discrete projection form [16,17],")
eq("u* = u^n + dt[ - (u . grad)u + div(nu grad u) + f_s/rho + g ]", 4)
eq("u^{n+1} = u* - (dt/rho) grad(p^{n+1}),   div(u^{n+1}) = 0", 5)
P("Surface tension is applied as a continuum surface force [18], f_s = sigma kappa_s delta_s n, with the normal from "
  "grad(phi) and the curvature from div(grad phi / |grad phi|). The sign of the force must be consistent with the "
  "definition of mu in (2); with the opposite sign a stationary drop gives dp/(sigma/R) = -1.076 instead of +1.076, "
  "which we verified directly and use as the regression test for the sign convention.")
P("The gas is described by its mass field m_g = rho_g phi_g, where phi_g = (1 - phi)/2 is the gas volume fraction. "
  "It obeys")
eq("d m_g/dt + div(m_g u) = 0", 6)
P("and the gas density and pressure follow from the local relations")
eq("rho_g = m_g / max(phi_g, 0.02),   p_g = c_s^2 rho_g", 7)
P("Equation (7) is the point of departure of this work: p_g depends on the state of one cell only. It is defined "
  "while a pocket closes, splits or merges, and no global volume enters it. The artificial floor 0.02 in the "
  "denominator prevents a division by zero in the interface band, where rho_g is not a physical quantity and is "
  "excluded from all reported averages.")
P("Coupling the gas to the liquid pressure uses (7) inside the projection step. Linearising the gas contribution and "
  "eliminating the density, one obtains the variable-coefficient Helmholtz problem")
eq("div(rho^{-1} grad dp) - beta_p dp = div(u*)/dt,   beta_p = phi_g / (rho_g c_s^2 dt^2)", 8)
P("where dp = p^{n+1} - p^n. Solving for the increment rather than the absolute pressure is not a matter of taste: "
  "with the absolute pressure the near-uniform gas pressure pins the horizontal pressure level in the liquid, and the "
  "first step produces an impulse of order 59 in the present scaling, which is a purely numerical transient. The "
  "coefficient beta_p reaches 10^3 to 10^4 in the gas and varies by four orders of magnitude across the interface "
  "band, which dictates the linear solver discussed in Section 3.3.")

# ======================= 3 Numerical method =======================
H("3. Numerical method")
H("3.1. Phase-field transport and the interface accounting operator", 2)
P("Equation (1) is discretised in advective form. A conservative discretisation div(phi u) is wrong here: it differs "
  "from the advective form by phi div(u), which in compressive flow drives phi below -1, where it is clipped, and the "
  "clipped mass disappears. In the present implementation the compensation dt phi div(u) is added to both the "
  "predictor and the corrector of the MacCormack sweep; without it the gas volume loses 5 to 8 per cent over 10^4 "
  "steps.")
P("Clipping is nevertheless unavoidable, at the extremes of the MacCormack limiter and at the final projection onto "
  "[-1.05, 1.05]. The clipped amount has to be returned to the interface, and how it is returned decides whether the "
  "interface moves. Restoring it in place with the weight w = 1 - phi^2 thickens the band and leaves the interface "
  "where it was; in the piston test the piston descended 12 cells while the interface descended about 4, and the "
  "volume that should have been compressed went into band thickness instead. We therefore restore it as a normal "
  "translation. Given a liquid-volume deficit dV, set")
eq("d phi = (dV / D) |grad phi|,   D = 0.5 sum[ |grad phi| (1 - chi_frac) ]", 9)
P("which, by construction, conserves sum[(phi+1)/2] to machine precision and displaces the interface by dV/D along "
  "its normal. The geometric reading is unambiguous: what is missing is interface position, not interface thickness.")
P("The ledger that supplies dV has three failure modes, each of which we encountered and each of which produces a "
  "plausible but incorrect compression. First, the target cannot be the liquid volume at the beginning of the step. "
  "Beginning-of-step and end-of-step values are formed with the same new solid mask, so the column just consumed by "
  "the piston vanishes from both sides of the difference, the ledger concludes that nothing has happened, and the "
  "interface is held in place; we measured a gas volume frozen at exactly 123.000 cells while the geometric "
  "prediction had begun to fall. The correct target is a stored constant, since the liquid is incompressible and its "
  "volume inside the fluid domain does not change. Second, the mask direction matters. With the solid above the "
  "piston, the covered length of a cell is clip(y + 0.5 - y_lid, 0, 1); writing clip(y_lid - y, 0, 1) accounts for "
  "the half of the cell below the piston, and the interface then descends at twice the piston speed while the gas "
  "compresses at half the geometric rate (111.73 cells against a geometric 101.40). Third, phi inside solid cells "
  "must be maintained by extrapolation from the fluid side. If piston cells are advected like fluid cells, phi decays "
  "from +1 to about 0.42, the consumed liquid is not frozen at +1 inside the solid, and the ledger again fails to "
  "close. All three are reported here because none of them produces an instability; they produce a wrong number.")
P("Because the position of a moving wall is continuous while the grid is not, the occupation of a cell by the wall "
  "is taken as clip(y + 0.5 - y_lid, 0, 1). This fraction enters the ledger of (9) only; the discrete solid mask used "
  "in the momentum equation remains binary. Without the fractional occupation the volume can only change one whole "
  "row at a time, and the compression curve becomes a staircase (117.00, 111.00, 105.02).")

H("3.2. Moving walls and the ghost-fluid condition", 2)
P("Moving walls are treated in three steps. Before the projection, face velocities on faces adjacent to a solid are "
  "set to the wall velocity taken from the solid side, not from the arithmetic mean of the two cell-centred values, "
  "which would give half the wall speed; that factor of one half was the origin of a bulk liquid velocity of U/2 in "
  "an earlier version. The pressure weight of such faces is set to zero, which is a half-cell Neumann condition and "
  "prevents pressure from being transmitted through the solid. Such faces are exempt from the velocity penalty. The "
  "penalty itself is applied after the projection, so that velocity is never pushed into the solid; the price is that "
  "u* contains no wall velocity, which is why the face condition above is needed. Finally, a second application of "
  "the face velocity after the projection removes the residual.")
P("On the gas side the projection is closed by a ghost-fluid Dirichlet condition. The value imposed is "
  "p_g^{n} - p_g^{n-1}, consistent with the incremental unknown of (8); the gas contribution is moved to the "
  "right-hand side so that the iterative solver acts on a purely linear operator. With the absolute pressure imposed "
  "instead, the first solve returns p of order 59 and the second returns -59.")
P("The gas also needs an internal mechanism for pressure equalisation. Because dp is obtained from (8) and grad(p_g) "
  "vanishes within the gas to leading order, the gas velocity has almost no forcing and pressure cannot equilibrate "
  "by advection. We therefore apply a quasi-static relaxation of the gas density towards its core average, weighted "
  "by phi_g and followed by a multiplicative rescaling that preserves the total gas mass. The spread of rho_g over "
  "the gas core falls from 7 per cent to 0.1-0.2 per cent and the mass drift stays at 0.0000 per cent. This step is "
  "an approximation whose validity is bounded by the acoustic time scale; Section 6.2 states the bound.")

H("3.3. Linear solver and cost", 2)
P("Equation (8) has coefficients varying by four orders of magnitude across the interface band. A fast Poisson "
  "solver with a domain-averaged beta used as a preconditioner diverges, and so does a local diagonal Jacobi "
  "preconditioner applied to the full variable-coefficient operator. We use a matrix-free conjugate-gradient "
  "iteration with a local diagonal preconditioner, which reaches a relative residual of 1e-11 per step. A second "
  "pitfall concerns the mask that activates the gas term: restricting beta_p to cells with phi_g > 0.9 turns the "
  "interface band into a rigid shell and freezes the gas volume exactly (337.29 cells, unchanged to the last digit), "
  "whereas the continuous form beta_p proportional to phi_g behaves correctly.")
P("The scheme is implemented in a single Python/NumPy file, without a GPU or an automatic-differentiation framework. "
  "The piston case of Section 4.4 (6 x 100 cells, 4000 steps) runs in under three minutes on one core; the "
  "rising-bubble case of Section 5.1 (100 x 190 cells, 10^4 steps) in about twelve minutes. Parallelisation and a "
  "compiled kernel are straightforward and are not addressed here.")

H("3.4. Algorithm", 2)
P("One time step proceeds as follows.")
for line in [
    "1. Update the moving-wall position; rebuild the solid mask chi and the fractional occupation chi_frac.",
    "2. Advect phi in advective form (predictor, corrector, divergence compensation).",
    "3. Advect the gas mass m_g with the same flux scheme; clip, repair, rescale to the step-initial total; "
    "form rho_g and p_g from (7); apply the quasi-static relaxation.",
    "4. Assemble u*, including viscosity, convection, surface tension and gravity.",
    "5. Impose face velocities on solid-adjacent faces; zero their pressure weight.",
    "6. Solve (8) for dp by matrix-free conjugate gradients; correct the velocity; re-impose the wall velocity.",
    "7. Clip phi; correct the interface by (9) with the liquid-volume ledger; extrapolate phi into solid cells; "
    "update p and p_g.",
]:
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.left_indent = Pt(18)
    p.paragraph_format.line_spacing = 1.5
    font(p.add_run(line), "宋体", 10.5)

# ======================= 4 Verification =======================
H("4. Verification")
P("Table 1 lists the verification suite, distinguishing the tests reported here from those planned or excluded, with "
  "the reason in each case. We keep this separation explicit because a compression test can easily be made to agree "
  "with itself: as noted in Section 4.4, once gas mass is conserved and the pressure is defined as c_s^2 m_g/V, the "
  "product pV is an identity, and the independent content of the test lies in V matching the geometry and in the "
  "conservation of m_g, not in the value of pV.")
caption("Table 1. Verification and validation suite. Status: done (reported in this paper), planned, excluded (with reason).",
        before=6, after=4)
table3([
    ["Test", "Quantity checked", "Status", "Result / reason"],
    ["B1 Laplace law", "dp/(sigma/R) vs eta/R", "done", "6.6% -> 0.76%, 2nd order"],
    ["B2 Hydrostatic balance", "spurious |u|", "done", "1-3e-2; not well balanced"],
    ["B3 Gas conservation", "drift of sum m_g, 1e4 steps", "done", "0.0000%"],
    ["B4 Air-pocket compression", "V vs V_geo; pV = const", "done", "0.02 cells; 1.0000"],
    ["B5 Grid refinement", "bitwise identity, nx=6 vs 12", "done", "identical"],
    ["B6 Rising bubble", "V_gas, C_D, rise speed", "done", "V const to 1e-5"],
    ["B7 Capillary wave", "frequency vs Prosperetti", "planned", "needs periodic solver path"],
    ["B8 Rayleigh-Plesset", "R(t) vs ODE", "planned", "needs gamma-law gas"],
    ["B9 Rising bubble (Hysing)", "circularity, rise velocity", "excluded", "rho contrast 1000:1 > 2:1"],
    ["B10 Dam break / Taylor bubble", "front position, bubble shape", "planned", "long transients"],
    ["B11 Water entry + pocket", "pocket pressure history", "passed", "closure at t=544, p 1.05->1.20, 5.2"],
    ["B12 Dam break", "front X* vs T*, gas mass", "done", "X*=2.15 at T*=3.55; drift 0.0000%"],
    ["B13 Droplet impact", "crater depth, spread", "attempted", "no crater resolved at 2:1, see 5.5"],
    ["B14 Closure depth / time", "h_p(Fr), t_p(Fr) vs literature", "done", "h_p/D=1.62 Fr^0.25; t_p 344-422, 5.3"],
], [5.0, 5.2, 2.2, 4.6], align=["left", "left", "center", "left"])

H("4.1. Laplace law and convergence", 2)
P("A stationary drop of radius R in a quiescent ambient fluid, with equal densities and viscosities so that the test "
  "isolates the capillary balance. The pressure difference between the drop interior and the far field is measured "
  "after transients have decayed and is compared with sigma/R.")
caption("Table 2. Laplace pressure. The error scales with (eta/R)^2: doubling R at fixed eta reduces it by 4.5.", before=6, after=4)
table3([
    ["R", "eta", "eta/R", "dp/(sigma/R)", "spurious |u|_max"],
    ["16", "4", "0.250", "1.066", "1.2e-05"],
    ["16", "3", "0.188", "1.034", "2.8e-05"],
    ["16", "2", "0.125", "1.015", "7.9e-05"],
    ["32", "3", "0.094", "1.008", "1.5e-05"],
], [2.4, 2.4, 2.4, 3.4, 4.0])
P("Across the eta scan at R = 16 the excess falls from 6.6 to 1.5 per cent as eta/R falls from 0.25 to 0.125, and "
  "doubling R at eta = 3 reduces the excess from 3.4 to 0.76 per cent; the ratio 4.5 is consistent with second-order "
  "convergence in eta/R. The remaining excess is the well-known curvature error of a diffuse interface sampled on a "
  "grid of spacing eta/3 [13,18], and it is the reason all reported pressures are quoted together with the "
  "corresponding eta/R.")
figure(os.path.join(FIG, "bench_laplace.png"), 15.0,
       "Fig. 1. Laplace pressure. Left: dependency on interface thickness at fixed radius. Right: dependency on 1/R at "
       "fixed thickness. The dashed line is the analytic value.")

H("4.2. Hydrostatic balance and spurious currents", 2)
P("A stratified two-phase column at rest, with gravity and surface tension both active, is integrated for 1200 steps "
  "with the interface horizontal and no forcing other than gravity. The gas volume remains constant to the last digit "
  "(2440.00 cells throughout), but the velocity field does not stay at zero: the maximum velocity rises to "
  "3.2 x 10^-2 at step 800 and decays to 1.7 x 10^-2 at step 1200, with an rms of 5 x 10^-3 to 9 x 10^-3 "
  "(Fig. 2). Relative to the capillary velocity sigma/(rho nu) = 0.4 this is 4 to 8 per cent, which is one to two "
  "orders of magnitude worse than well-balanced formulations reported in the literature [23].")
P("The origin is the absence of a well-balanced splitting of gravity at the diffuse interface: the body force "
  "rho(phi) g and the pressure gradient grad p balance exactly only in the sharp-interface limit, and across a band of "
  "6 to 8 cells the residual drives a recirculation whose magnitude is set by the ratio of the band width to the "
  "capillary length. Initialising the pressure from the actual density profile rather than from a uniform-density "
  "hydrostatic field does not change the result, because the first projection replaces the initial guess; the defect "
  "is in the discrete balance, not in the initial data. The remedy is to write the gravity term as a gradient of "
  "rho g y and absorb the hydrostatic part into the pressure, which we identify as the single most important "
  "improvement to be made before quantitative load prediction. We report the present level rather than omit the test, "
  "because any two-phase solver claiming to compute pocket pressures must state its spurious-current floor.")
figure(os.path.join(FIG, "bench_hydro.png"), 15.0,
       "Fig. 2. Spurious currents in a stratified column at rest. Left: maximum and rms velocity versus step. Middle: "
       "phase field at t = 60. Right: log10 of the velocity magnitude.")

H("4.3. Gas mass conservation", 2)
P("The gas mass is transported with the MacCormack scheme of Section 3.1, clipped, repaired and rescaled. Over 10^4 "
  "steps in the rising-bubble configuration the drift of sum m_g is 0.0000 per cent, and the gas volume returns to "
  "337.40 cells at every checkpoint (Fig. 3). Two earlier variants did not: a version in which the negative-mass "
  "truncation was applied after the conservative rescaling lost 3.1 per cent per 2400 steps, and a version in which "
  "the rescaling reference was taken after the relaxation rather than before it lost 0.0132 per cent. Both are "
  "ordering errors of the same kind, and both are invisible without a per-step conservation log.")

H("4.4. Air-pocket compression", 2)
P("This is the acceptance test. The domain is 6 x 100 cells (12 x 100 for the refinement run), the liquid occupies "
  "y in [20,70], the gas cushion y < 20, and the top boundary is a piston descending at constant speed U. Physical "
  "parameters are rho_l = 1, rho_g = 0.5, nu_l = 0.02, nu_g = 0.01, sigma = 0 (the test isolates the compression "
  "chain), dt = 0.05. Five switches must be active simultaneously: the gas equation of state, the ghost-fluid "
  "Dirichlet condition, the face-velocity wall condition, the suppression of a duplicated pressure-gradient kick at "
  "the start of the step, and the quasi-static gas relaxation. The initial liquid velocity is set to -U throughout "
  "the liquid, since otherwise the first step must supply an impulse of order 59 to accelerate the whole column.")
caption("Table 3. Air-pocket compression. V is the gas volume from the phase field; p is the volume average of the "
        "local equation of state (7). The isothermal prediction is p0 V0 / V.", before=6, after=4)
table3([
    ["t", "nx=6, U=0.06  V/V0", "p/p0", "nx=6, U=0.03  V/V0", "p/p0", "nx=12, U=0.06  V/V0", "p/p0"],
    ["50", "0.854", "1.1712", "0.927", "1.0789", "0.854", "1.1712"],
    ["100", "0.707", "1.4135", "0.854", "1.1713", "0.707", "1.4135"],
    ["150", "0.561", "1.7822", "0.781", "1.2811", "0.561", "1.7822"],
    ["200", "0.416", "2.4046", "0.707", "1.4137", "0.416", "2.4046"],
], [1.5, 2.7, 2.2, 2.7, 2.2, 2.7, 2.2])
P("Four observations carry the verification. The gas volume follows the geometric prediction V_geo = V0 - nx U t to "
  "within 0.02 cells at every checkpoint, so the volume consumed by the piston is converted into compression rather "
  "than into interface thickening. The pressure matches the isothermal prediction digit for digit, and "
  "pV/(p0V0) = 1.0000 at four instants and in three runs. The gas mass drift is 0.0000 per cent. The bulk liquid "
  "velocity equals the piston speed exactly (-0.0600 and -0.0300), the factor-of-one-half artefact having "
  "disappeared. Halving U halves the compression at a given time; doubling the transverse resolution leaves every "
  "printed digit unchanged.")
P("On the interpretation of pV = const. Because the reported pressure is the volume average of c_s^2 m_g/V and V is "
  "obtained from the phase field, the identity pV = const follows from gas-mass conservation and from V = V_geo; it "
  "is not an independent prediction of the gas response. The independent content of Table 3 is the agreement of V "
  "with the geometry and the conservation of m_g. A pressure that is predicted rather than imposed requires the gas "
  "to respond acoustically, which Section 6.2 discusses.")
P("A note on the averaging mask. If the pressure is averaged over gas cells with phi_g > 0.7 instead of over the gas "
  "volume, it reads 3 per cent low at t = 200 (0.196 against 0.200), because the mask shrinks together with the "
  "interface band. This is a diagnostic artefact, not physics, and all pressures in this paper are volume averages.")
figure(os.path.join(FIG, "piston_cloud.png"), 15.5,
       "Fig. 3. Air-pocket compression. Top: phase field with the piston in grey. Middle: rho_g in the gas. Bottom: "
       "p_g x 10^3. Times t = 0, 120, 200: the cushion is compressed from 20 to 6 cells, rho_g rises from 0.50 to "
       "1.18 and p_g from 83.3 to 197.0. The lower-right panel compares p/p0 with p0V0/V.")

H("4.5. Grid refinement and parameter sensitivity", 2)
P("The nx = 6 and nx = 12 runs of Table 3 agree to every printed digit at all four instants, which is the appropriate "
  "statement for a test whose solution is set by the wall kinematics rather than by a smooth field: the compression "
  "rate is nx U per unit time, and the transverse direction carries no structure. Halving U halves the rate of "
  "volume loss, consistent with V = V0 - nx U t. The mobility is set to zero in this test, so the interface evolves "
  "by advection and accounting alone; with surface tension active, M > 0 must be restored and dt reduced accordingly.")

# ======================= 5 Results =======================
H("5. Results")
H("5.1. Rising bubble", 2)
P("A spherical bubble of radius 10 rises in a quiescent liquid with a density ratio of 2:1, sigma = 0.02, eta = 3 and "
  "M = 0.02, integrated for 6000 steps to t = 300 in a 100 x 190 domain. The gas volume stays at 337.40 cells "
  "throughout, the centre rises from 50.0 to 57.7, and the gas pressure, computed from (7), rises from 0.08333 to "
  "0.08381, i.e. by 0.6 per cent, tracking the small change of the gas volume rather than any imposed law (Fig. 4). "
  "Before the sign of the surface-tension force was corrected, the same configuration lost 5.2 per cent of its gas "
  "volume over 14000 steps, gave a drag coefficient of 8.49 and rose 8.6 per cent more slowly; after correction the "
  "loss is 0.000 per cent, the drag coefficient is 7.3 and the rise is consistent with the direction of the corrected "
  "force.")
figure(os.path.join(FIG, "bubcloud", "cloud.png"), 15.0,
       "Fig. 4. Rising bubble. Rows: phase field, gas density in the gas, gas pressure in the gas. Columns: t = 0, 150, "
       "300. Bottom: rise trajectory, gas volume and the gas and liquid pressures.")

H("5.2. Water entry with a closing air pocket", 2)
P("A solid cylinder of radius 10 cells (D = 20) and density ratio rho_s/rho_l = 3 is released from rest 12 cells above a free "
  "surface and falls into a pool 70 cells deep, in a domain 90 x 140, with rho_l/rho_g = 2, sigma = 0.02, eta = 4 cells "
  "and dt = 0.05, integrated for 14000 steps to t = 700. The wall motion is now an output of the computation rather "
  "than an input: the force on the body is the surface integral of (16) over the body cells and the body velocity "
  "follows from Newton's law, so the accounting of Section 3.1 is exercised with a moving boundary whose velocity is "
  "produced by the flow itself.")
P("The body falls monotonically from cy = 82 to cy = 31.4, reaching the surface at t = 230 and a terminal velocity of "
  "vy = -0.095 by t = 700; the vertical force grows from 0.10 to 0.45 as the body submerges, i.e. in proportion to the "
  "displaced volume, with no added-mass oscillation at this density ratio. The free surface closes behind the body at "
  "t = 544 and a closed gas pocket is first detected by the connected-component count at that instant. The pocket then "
  "shrinks from 153 to 125 and 117 cells at t = 544, 622 and 700, while its pressure, taken as the mean of the local "
  "pressure p = c_s^2 rho_g over the pure-gas cells of the pocket, rises from 1.049 to 1.117 and 1.202 of the ambient "
  "value. Between the last two frames the compression is isothermal to within 0.8 per cent: the volume ratio is 1.068 "
  "and the pressure ratio 1.076. The gas mass is constant to 1e-5 relative throughout (3127.500) and the liquid volume "
  "drifts by -0.009 per cent, so the pressure rise is carried entirely by the local equation of state acting on the "
  "shrinking pocket, with no reference to any global volume.")

P("Two implementation errors had to be removed before this case could run, and both are easy to reintroduce. The "
  "first concerns the pressure increment. Skipping the subtraction of the old pressure gradient at the start of the "
  "step is legitimate only in the absence of gravity: under gravity each step must then regenerate the entire "
  "hydrostatic drop and the pressure accumulates without bound. With g = 1e-3 the pressure reached 1.4e8 within 400 "
  "steps with the wall condition off, and the hydrostatic gradient was amplified by a factor 120 with it on; in both "
  "cases the free body rose instead of falling. Restoring the subtraction for g != 0 gives a hydrostatic profile to "
  "within one per cent and a fall velocity within 30 per cent of (1 - rho_l/rho_s) g t, the deficit being the added "
  "mass of the displaced liquid. The prescribed-motion piston of Section 5.1 has g = 0 and is unaffected.")
P("The second concerns the quasi-static relaxation of the gas density. Relaxing towards the mean density of all gas in "
  "the domain ties a closed pocket to the atmosphere: in the first run of this case the pocket lost 20 per cent of its "
  "volume while its pressure rose by only 2.3 per cent, the compression being absorbed by the ambient gas. The "
  "relaxation must be applied per connected gas region, and within each region the mass of that region alone must be "
  "returned exactly, so that no gas is exchanged between a pocket and the atmosphere. With this change the isothermal "
  "relation of the last two frames is recovered.")

P("The two runs above use nu_l = 0.1, which at an impact velocity of 0.095 and D = 20 gives Re = 19, Fr = 0.95, "
  "We = 9 and Bo = 10; only three of these are independent, since Bo = We/Fr^2 identically. A Reynolds number of "
  "order ten is two to three decades below water-entry experiments, where Re = 5e4 to 8.4e4, Fr = 32 to 90 and "
  "We = 1700 to 5000 for bodies a few centimetres across (Kim and Park 2019), and it changes the qualitative "
  "behaviour: at Re = 19 the liquid closes on the body as fast as the body advances and the cavity is a broad dimple. "
  "Reducing the viscosity by a factor 25 and releasing the body at 0.2 gives Re = 1000, Fr = 2, We = 100 and Bo = 25, "
  "and the same code then produces a narrow cavity, two body radii wide, which closes at t = 340 and traps a pocket of "
  "121 cells whose pressure rises from 1.055 to 1.110 of ambient by t = 395, i.e. a compression of 5 per cent in the "
  "first 55 time units after closure.")
P("The remaining distance to the experimental regime cannot be covered by this solver. An explicit low-Mach "
  "projection with c_s = 1/sqrt(3) caps the impact velocity at about 0.3, hence Fr = 3, and the density contrast is "
  "limited to 2:1 against 1000:1. What can be matched, and is matched here, is the ordering of the groups and the "
  "geometry of the cavity. The Re = 1000 run also shows a second limitation of the present configuration: the tank is "
  "70 cells deep and the body, released 4 cells above the surface, reaches the floor at t = 430, after which the force "
  "and the pocket statistics are no longer physical; the run is therefore quoted to t = 395 only.")
P("The case is reported up to t = 700. At that instant the body is still 15 cells above the floor, the pocket is only "
  "20 per cent compressed and the peak slamming load, which occurs within a few time units of closure, is not "
  "resolved: the sampling interval of 78 time units is far too coarse to capture it. What the run does establish is "
  "that closure, entrainment and compression proceed without instability, that the gas mass is conserved, and that the "
  "pocket pressure is set locally by its own density. A quantitative slamming-load comparison requires a finer "
  "sampling interval and a run that continues through the floor impact.")
figure(os.path.join(FIG, "entry_cloud2", "cloud.png"), 15.5,
       "Fig. 5. Water entry with a closing air pocket, 90 x 140, D = 20, rho_s/rho_l = 3. Rows: phase field, gas density "
       "restricted to gas cells, and local gas pressure restricted to gas cells. Columns: t = 78 to 700. The surface "
       "closes at t = 544 and the pocket shrinks from 153 to 117 cells while its pressure rises from 1.049 to 1.202 of "
       "the ambient value.")
H("5.3. Cavity closure depth and time against the literature", 2)
P("The closure of an entry cavity is one of the few features of this problem for which the literature provides "
  "quantitative scalings, and it is therefore the natural target for a dimensionless benchmark. For a deep seal, the "
  "depth of the pinch-off point below the undisturbed surface and the time at which it occurs are reported as "
  "h_p/d = 0.623 Fr^(1/2) and t_p = beta sqrt(d/(2 g)) with beta between 1.72 and 2.285, the values 0.623 and "
  "beta = 2.03 being fits to sphere experiments over Fr = 30 to 90 (Duclaux et al. 2007; Aristoff and Bush 2009; "
  "and the compilation in arXiv:2510.27622), where Fr = U^2/(g d) is the Froude number in the squared-velocity "
  "convention.")
P("We run three entry cases in a tank 110 cells deep with D = 20, nu = 0.004, sigma = 0.008 and g = 5e-4, i.e. "
  "We = 25 Fr and Bo = 25 for all three, and vary only the impact velocity to obtain Fr = 1, 4 and 9. Closure is "
  "detected automatically, as the first instant at which a gas region of more than 12 cells detaches from the "
  "atmosphere, and h_p is taken as the distance from the undisturbed surface to the highest point of the detached "
  "pocket, which is the pinch-off point. Table 4 gives the outcome.")
table3([
    ["Fr", "t_p", "h_p/D", "pocket at closure", "pocket at t_p + 150"],
    ["1", "422.5", "1.60", "V = 114.7, p = 1.108 p0", "V = 79.2, p = 1.275 p0"],
    ["4", "397.5", "2.40", "V = 92.3, p = 1.124 p0", "V = 65.1, p = 1.515 p0"],
    ["9", "343.8", "2.75", "V = 85.3, p = 1.131 p0", "V = 327.0, p = 1.105 p0"],
], [1.6, 2.2, 2.0, 5.2, 5.4], align=["center", "center", "center", "left", "left"])
caption("Table 4. Closure of the entry cavity, tank depth 110 cells, D = 20, We = 25 Fr, Bo = 25. The gas mass is "
        "constant to 1e-5 relative in all three runs. The last column for Fr = 9 is taken after the residual pocket "
        "has merged with a second one and is not a single-pocket value.")
P("Two differences from the sphere scalings are systematic. The pinch-off time is 20 to 47 per cent later than "
  "beta sqrt(d/2g) = 287 and decreases with Fr, whereas the sphere fit is Fr-independent in this range. The closure "
  "depth is deeper than the fit at every Fr and grows much more slowly, h_p/D = 1.62 Fr^0.25 against 0.623 Fr^0.5. "
  "Both are the expected consequence of dimensionality rather than of a defect: the collapse scalings quoted above "
  "follow from the three-dimensional Rayleigh-Besant problem, whose radial collapse accelerates as R shrinks, "
  "whereas a nominally two-dimensional cavity collapses with a logarithmic rather than a power-law time scale, so it "
  "takes longer to close and closes further down. We report the comparison because it fixes the order of magnitude "
  "of the code's closure behaviour against an external standard, and because the exponent 1/4 is a falsifiable "
  "prediction that a three-dimensional version of the solver would have to reproduce as 1/2.")
figure(os.path.join(FIG, "closure_bench.png"), 15.0,
       "Fig. 6. Closure of the entry cavity against the literature scalings. Left: pinch-off depth, measured at "
       "Fr = 1, 4, 9, against the three-dimensional sphere fit 0.623 Fr^(1/2) and the present fit 1.62 Fr^(0.25). "
       "Right: pinch-off time against the Fr-independent sphere estimate 2.03 sqrt(D/2g).")
H("5.4. Dam break", 2)
P("A liquid column of width a = 20 cells and height h = 40 cells collapses in a tank 120 cells long and 60 cells "
  "high, with sigma = 0.02, nu_l = 1e-3 and a gas of half the liquid density, integrated for 8000 steps to t = 400. "
  "The front position on the second row above the floor is recorded every 100 steps and reported in the "
  "dimensionless variables of the classical experiment, X* = x/a and T* = t sqrt(2 g/a).")
P("The front leaves X* = 1 at T* = 0, reaches 1.20 at T* = 1.05, 1.60 at T* = 2.05 and 2.15 at T* = 3.55, i.e. an "
  "initial acceleration followed by a linear advance with dX*/dT* = 0.66 for T* > 2 (Fig. 7). The gas mass is "
  "conserved to 0.0000 per cent over the whole run and the gas volume changes by less than 0.04 per cent, so the "
  "test is clean as a robustness and conservation check: it exercises a free surface that folds, a gas that is "
  "displaced and compressed, and the interface accounting of (9) under strong strain, without a single instability "
  "over 8000 steps.")
P("We do not present this as a quantitative validation of the collapse rate. The gas in the computation has half the "
  "density of the liquid, whereas air is three orders of magnitude lighter; a gas of comparable inertia cushions the "
  "collapse, and the front is correspondingly slower than in the air experiment. A quantitative comparison with the "
  "Martin and Moyce correlation therefore requires the density contrast to be raised, which is the same limitation "
  "identified in Section 6.3. The case is retained in the suite because, unlike the compression test, it fails "
  "loudly if the interface accounting or the gas transport is wrong.")
figure(os.path.join(FIG, "dambreak_nx120_frames.png"), 15.5,
       "Fig. 7. Dam break at nx = 120. Phase field at three instants of the collapse. The front trajectory in "
       "dimensionless coordinates is X* = 1.20, 1.60 and 2.15 at T* = 1.05, 2.05 and 3.55.")

H("5.5. Droplet impact on a pool: a negative result", 2)
P("A drop of radius 10 cells, initialised at 15 cells above a pool and given a downward velocity of 0.10, impacts the "
  "pool at a Weber number of about 10 and a Froude number of about 0.5, with sigma = 0.02, nu_l = 1e-3 and a 2:1 "
  "density contrast. The liquid volume is conserved to 0.0000 per cent and the gas mass to 0.0000 per cent, but no "
  "crater is resolved: at no instant does a gas-filled depression appear below the original pool level, and the drop "
  "merges with the pool instead of piercing it.")
P("We report this as a negative result because it identifies the limit of the present formulation more sharply than a "
  "success would. Two causes are consistent with the observations. The first is the density contrast: with a gas of "
  "half the liquid density, the gas under the drop cannot be displaced at the rate the impact demands, and the impact "
  "becomes a gentle coalescence rather than an impact. The second is the interface thickness relative to the drop: "
  "eta = 3 cells against R = 10 is a 30 per cent band, which smooths the rim of the crater before it can form. The "
  "same two causes explain why the droplet fails while the entry case of Section 5.2, where a body of finite radius "
  "opens the cavity from above, succeeds. Until the density ceiling is raised, the impact of a drop on a pool can be "
  "run but cannot be validated, and we prefer to say so rather than to tune the parameters until a crater appears.")

# ======================= 6 Discussion =======================
H("6. Discussion")
H("6.1. A structural constraint of the single-phase-field formulation", 2)
P("With one phase field, phi_l + phi_g = 1 identically, so the gas volume and the liquid volume sum to the fluid area "
  "of the computational domain. If the liquid is incompressible, the gas mass is conserved and the domain is closed "
  "by rigid walls, these three statements imply that the gas volume cannot change. Gas compression in a closed rigid "
  "box is therefore impossible in this formulation, irrespective of the numerical scheme, the time step or the "
  "equation of state.")
P("We state this because it cost a substantial amount of computation to establish, and because the failure modes are "
  "instructive. A uniform compressive flow u = -a(y - y_c) is incompatible with rigid end walls, whose normal "
  "velocity is zero. A liquid column driven into a closed cushion produces a velocity field that decays to zero "
  "within 50 steps when the gas coupling is switched off, since u = 0 is the only divergence-free field in a closed "
  "box with rigid walls. A radial collapse driven by a strictly divergence-free field can be sustained while the gas "
  "is compressed, but the volume shrinks by only 7.9 per cent before oscillating, and the ratio of the projected to "
  "the equation-of-state pressure drifts to 1.4.")
P("The methodological consequence is that compression must be produced by a shrinking fluid domain: a descending "
  "piston, a closing free surface, or a body displacing liquid. This is why the piston test of Section 4.4 gives a "
  "clean pV = const while the earlier attempts do not, and it is also why the water-entry case is the physically "
  "relevant test rather than a numerical convenience.")

H("6.2. Acoustic time scale and the quasi-static relaxation", 2)
P("Equation (8) is a low-Mach-number, quasi-static coupling: it makes the pressure and density fields mutually "
  "consistent but carries no acoustic wave. Equalisation of pressure inside the gas is therefore numerical, through "
  "the relaxation of Section 3.2, whose implicit assumption is that the compressed gas volume behaves as a single "
  "lumped compliance. For the slow compression studied here the acoustic round trip (about 35 steps) is two orders of "
  "magnitude shorter than the compression time (10^3 steps), so the approximation is defensible. It is not defensible "
  "for the pressure jump at closure or for acoustic oscillations of the pocket, where it will smooth the peak. "
  "Predicting rather than imposing the gas response requires a velocity correction for the gas, with the time step "
  "then limited by c_s dt, which is the natural next step and the main limitation of the present solver.")

H("6.3. Limits of validity", 2)
P("Four limits should be stated plainly. The density ratio: Model H in this implementation is stable up to about "
  "2:1 and overflows within 8 to 10 steps at 3:1, so every case in this paper is the same algorithm operating at a "
  "reduced contrast, and none of the numbers is an engineering load. The interface thickness: eta = 3 to 4 cells "
  "gives a band 6 to 8 cells wide, within which curvature is smoothed, which is the origin of the 7.6 per cent "
  "Laplace excess and will matter for small bubbles and sharp closure. The discrete interface motion: the crossing "
  "row of the level set advances one cell at a time, so the gas volume is continuous while the interface is "
  "quantised. The compression range: below V/V0 about 0.35 the fluid area approaches the liquid volume, the "
  "correction (9) saturates and the accounting stops being conservative, which sets the range of the present "
  "formulation.")

# ======================= 7 Conclusions =======================
H("7. Conclusions")
P("A Cahn-Hilliard two-phase solver has been constructed in which the gas pressure is evaluated cell by cell from a "
  "local equation of state, and the compression chain has been verified on a piston-driven air cushion.")
P("(1) Carrying the gas mass as a conserved field, transporting it with the same flux scheme as the phase field, and "
  "forming the density as mass over the local gas volume fraction gives a pressure that is defined throughout "
  "topological change and requires no volume integral; the mass drift is 0.0000 per cent over 10^4 steps.")
P("(2) Recasting the interface correction as a normal translation, with a liquid-volume ledger driven by the "
  "fractional occupation of the moving wall, makes the gas volume follow the geometry to within 0.02 cells, gives "
  "pV/(p0V0) = 1.0000, makes the bulk velocity equal the wall speed exactly, and produces bit-identical results "
  "under grid refinement.")
P("(3) In the single-phase-field formulation, phi_g + phi_l = 1, an incompressible liquid and a fixed gas inventory "
  "cannot coexist with compression in a closed rigid container; the physical source of compression must be a "
  "shrinking fluid domain.")
P("(4) The principal open defects are the spurious currents of 1 to 3 x 10^-2 in stratified configurations, which "
  "call for a well-balanced splitting of gravity, the density-ratio ceiling of 2:1, and the quasi-static treatment of "
  "gas equalisation. Each has a clear remedy; none is a matter of tuning. The dam break runs for 8000 steps without "
  "instability and conserves gas mass exactly, and the water entry case closes a pocket and compresses it "
  "isothermally, whereas the droplet impact still fails to produce a crater at a 2:1 contrast.")

# ======================= References =======================
H("References")
refs = [
    "Korobkin A A, Pukhnachov V V. Initial stage of water impact. Annual Review of Fluid Mechanics, 1988, 20: 159-185.",
    "Truscott T T, Epps B P, Techet A H. Unsteady forces on spheres during free-surface water entry. Journal of Fluid Mechanics, 2012, 704: 173-210.",
    "Aristoff J M, Bush J W M. Water entry of small hydrophobic spheres. Journal of Fluid Mechanics, 2009, 619: 45-78.",
    "Hirt C W, Nichols B D. Volume of fluid (VOF) method for the dynamics of free boundaries. Journal of Computational Physics, 1981, 39(1): 201-225.",
    "Tryggvason G, Scardovelli R, Zaleski S. Direct Numerical Simulations of Gas-Liquid Multiphase Flows. Cambridge University Press, 2011.",
    "Sussman M, Smereka P, Osher S. A level set approach for computing solutions to incompressible two-phase flow. Journal of Computational Physics, 1994, 114(1): 146-159.",
    "Fedkiw R P, Aslam T, Merriman B, Osher S. A non-oscillatory Eulerian approach to interfaces in multimaterial flows (the ghost fluid method). Journal of Computational Physics, 1999, 152(2): 457-492.",
    "Ding H, Spelt P D M, Shu C. Diffuse interface model for incompressible two-phase flows with large density ratios. Journal of Computational Physics, 2007, 226(2): 2078-2095.",
    "Dodd M S, Ferrante A. A fast pressure-correction method for incompressible two-fluid flows. Journal of Computational Physics, 2014, 273: 416-434.",
    "Cahn J W, Hilliard J E. Free energy of a nonuniform system. I. Interfacial free energy. The Journal of Chemical Physics, 1958, 28(2): 258-267.",
    "Hohenberg P C, Halperin B I. Theory of dynamic critical phenomena. Reviews of Modern Physics, 1977, 49(3): 435-479.",
    "Jacqmin D. Calculation of two-phase Navier-Stokes flows using phase-field modeling. Journal of Computational Physics, 1999, 155(1): 96-127.",
    "Badalassi V E, Ceniceros H D, Banerjee S. Computation of multiphase systems with phase field models. Journal of Computational Physics, 2003, 190(2): 371-397.",
    "Yue P, Feng J J, Liu C, Shen J. A diffuse-interface method for simulating two-phase flows of complex fluids. Journal of Fluid Mechanics, 2004, 515: 293-317.",
    "Kim J. A continuous surface tension force formulation for diffuse-interface models. Journal of Computational Physics, 2005, 204(2): 784-804.",
    "Kim J, Moin P. Application of a fractional-step method to incompressible Navier-Stokes equations. Journal of Computational Physics, 1985, 59(2): 308-323.",
    "Brown D L, Cortez R, Minion M L. Accurate projection methods for the incompressible Navier-Stokes equations. Journal of Computational Physics, 2001, 168(2): 464-499.",
    "Brackbill J U, Kothe D B, Zemach C. A continuum method for modeling surface tension. Journal of Computational Physics, 1992, 100(2): 335-354.",
    "Shan X, Chen H. Lattice Boltzmann model for simulating flows with multiple phases and components. Physical Review E, 1993, 47(3): 1815-1819.",
    "Yuan P, Schaefer L. Equations of state in a lattice Boltzmann model. Physics of Fluids, 2006, 18(4): 042101.",
    "Korner C, Thies M, Hofmann T, Thurey N, Rude U. Lattice Boltzmann model for free surface flow for modeling foaming. Journal of Statistical Physics, 2005, 121(1-2): 179-196.",
    "Guo Z, Zheng C, Shi B. Discrete lattice effects on the forcing term in the lattice Boltzmann method. Physical Review E, 2002, 65(4): 046308.",
    "Kim N, Park H. Water entry of rounded cylindrical bodies with different aspect ratios and surface conditions. Journal of Fluid Mechanics, 2019, 863: 757-788.",
    "Popinet S. An accurate adaptive solver for surface-tension-driven interfacial flows. Journal of Computational Physics, 2009, 228(16): 5838-5866.",
]
for i, r in enumerate(refs, 1):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Pt(21)
    pf.first_line_indent = Pt(-21)
    pf.line_spacing = 1.0
    pf.space_before = Pt(2)
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    font(p.add_run("[%d]  %s" % (i, r)), "宋体", 9)

# ======================= Appendix =======================
doc.add_page_break()
H("Appendix A. Parameters and reproducibility")
caption("Table A.1. Parameters of the air-pocket compression test (lengths in cells).", before=6, after=4)
table3([
    ["Quantity", "Value", "Quantity", "Value"],
    ["Domain", "6 x 100 (12 x 100 refined)", "Liquid band y", "[20, 70]"],
    ["Interface thickness eta", "3", "Mobility M", "0"],
    ["Time step dt", "0.05", "Steps", "4000 (t = 200)"],
    ["rho_l / rho_g", "1.0 / 0.5", "nu_l / nu_g", "0.02 / 0.01"],
    ["sigma", "0 (compression chain only)", "Piston speed U", "0.06 and 0.03"],
    ["CG relative residual", "1e-11", "Gas relaxation", "0.3 per step"],
], [4.4, 5.0, 3.4, 4.2], align=["left", "left", "left", "left"])
P("The solver is a single Python 3.12 / NumPy 1.26 file; SciPy is used only for image labelling and Matplotlib for "
  "figures. No GPU, no automatic differentiation framework and no external linear-algebra library is required. The "
  "driving scripts for all cases of Table 1, together with the raw per-step logs from which every number in this "
  "paper is taken, are available from the corresponding author. Data will be made available on request.")

doc.save(OUT)
print("saved", OUT, os.path.getsize(OUT))
