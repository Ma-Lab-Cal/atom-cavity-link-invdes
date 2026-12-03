"""Fig. 1: the network node and link (schematic), the timing of one excitation, and the trapped atom over design A: the
sigma+ component |E_sigma+| of the single-photon field of the cavity mode, from the stored C maps
(C = 4 d^2 |E_sigma+|^2 / (hbar^2 kappa gamma)), the nodes of the tweezer standing wave and the thermal cloud on the
plane y = 0 and on the x-y plane through the trap. The cloud is drawn as atoms sampled from it and as contours of its
Boltzmann distribution in the simulated tweezer potential at one, two and three standard deviations, i.e. where U rises
by n^2 k_B T / 2 above the trap minimum of the plane (needs hs.json from hs.py and the --dump_fields output of the
run v7_paper_hsA, data/runs/v7_paper_hsA/fields_it000.npz).

    python fig1.py
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle, Wedge

from registry import RUNS
from atomcavity.constants import DIPOLE_MOMENT_CYCLING, GAMMA_RB, HBAR  # noqa: E402 (registry puts src/ on the path)
from style import INK, MM, data, label, save, setup

BLUE = '#2a78d6'       # the cavity field and the fibres
PURPLE, PULSE = '#5a3f8f', '#bba9d9'     # the pi pulse: text and arrows, and its fill in b
GREEN, GATE = '#2f7d3a', '#dcefd9'       # the detectors in a and the window they are on in b
RED = '#c0392b'       # the atom and its label in a
T0 = -800             # b: start of the time axis (ps), so that 'pi pulse' fits left of the pulse
SA = 6.0              # a: mm per um on both axes; the nanobeams are design A to scale


def load():
    return np.load(RUNS / 'v7_paper_hsA' / 'fields_it000.npz')


setup()
D = data()
TM = D['timing']
LAY = D['designs']['A']['layout']                # design A's holes and beam edges (x from the trap)
F = load()


def E_sig(C):
    """|E_sigma+| (V/m) of the single-photon field from C: g = d |E_sigma+| / hbar, C = 4 g^2 / (kappa gamma)."""
    kappa = 2 * np.pi * float(F['kappa_2pi_GHz']) * 1e9
    return HBAR * np.sqrt(C * kappa * GAMMA_RB) / (2 * DIPOLE_MOMENT_CYCLING)
norm = LogNorm(vmin=1.4, vmax=140)                  # |E_sigma+| (kV/m), both maps
XL, ZL, YL = (-1.6, 1.6), (-0.15, 0.58), (-0.38, 0.38)   # map windows (um): x from the trap, z from the top surface
TW = '#7fe3f0'                                      # tweezer nodes and the cloud's contours
KT_UK = 100.0                                       # cloud temperature (uK)
SD_LEVELS = [n ** 2 * KT_UK / 2 for n in (1, 2, 3)]  # U - U_min (uK) at one, two, three standard deviations


def cloud_contours(ax, a, b, U, box):
    """Contours of exp(-U / k_B T) at 1, 2, 3 standard deviations, around the trap minimum inside box (a0, a1, b0, b1)."""
    A, B = np.meshgrid(a, b, indexing='ij')
    inside = (A >= box[0]) & (A <= box[1]) & (B >= box[2]) & (B <= box[3])
    u0 = U[inside].min()
    Um = np.where(inside, U - u0, np.inf)
    ax.contour(a, b, Um.T, levels=SD_LEVELS, colors=[TW], linewidths=0.55, linestyles='-', alpha=0.95, zorder=4)

wM = 124.0                                          # map width (mm); heights follow from the true scale
xM = 26.0                                           # map left edge (mm): maps + colour bar centred
s = wM / (XL[1] - XL[0])                            # mm per um
hC, hD = s * (ZL[1] - ZL[0]), s * (YL[1] - YL[0])
hA = 31.5                                           # schematic height (mm), 1 mm per unit of its y axis (3.5-35)
H = 9.0 + hD + 3.5 + hC + 1.5 + hA + 2.5            # figure height (mm)
fig = plt.figure(figsize=(183 * MM, H * MM))
axA = fig.add_axes([0.02, (H - 2.5 - hA) / H, 0.96, hA / H]); axA.set_axis_off()
axT = fig.add_axes([76.0 / 183, (H - 2.5 - hA + 17.5) / H, 33.0 / 183, 11.0 / H])   # panel b, between the nodes (y 21-32)
axD = fig.add_axes([xM / 183, 9.0 / H, wM / 183, hD / H])
axC = fig.add_axes([xM / 183, (12.5 + hD) / H, wM / 183, hC / H])
cax = fig.add_axes([(xM + 3.0 + wM) / 183, 9.0 / H, 2.0 / 183, (3.5 + hD + hC) / H])

# ── a: schematic ────────────────────────────────────────────────────────────────────────────────
axA.set_xlim(0, 183); axA.set_ylim(3.5, 35)


LX, LW = np.array(LAY['x']), np.array(LAY['w_half_nm']) * 1e-3     # design A's beam edge (um from the trap)
YB = 19.2 - SA * float(np.interp(0.0, LX, LW))      # a: beam axis, so that the beam's top edge at the atom is at 19.2


def node(x0, flip=False, name='A'):
    s_ = -1 if flip else 1
    L = 62
    xs = (x0, x0 + s_ * L)
    lo, hi = min(xs), max(xs)
    xa = x0 + s_ * 33
    # design A (top view, to scale), its output waveguide towards the coupler: x < 0 of the design points inwards
    X = xa - s_ * SA * LX
    k = (X >= lo) & (X <= hi)
    o = np.argsort(X[k]); Xk, Wk = X[k][o], SA * LW[k][o]
    axA.add_patch(Polygon(np.r_[np.c_[Xk, YB + Wk], np.c_[Xk[::-1], YB - Wk[::-1]]], closed=True,
                          fc='#c9ccd1', ec=INK, lw=0.5))
    for xi, a_, b_ in zip(LAY['pos'], LAY['sx'], LAY['sy']):
        xc_, a_ = xa - s_ * SA * xi, SA * a_ * 1e-3
        if lo < xc_ - a_ / 2 and xc_ + a_ / 2 < hi:
            axA.add_patch(Ellipse((xc_, YB), a_, SA * b_ * 1e-3, fc='white', ec='none'))
    # tweezer: converging beam from above, standing wave fringes, atom
    axA.add_patch(Polygon([(xa - 7.5, 35), (xa + 7.5, 35), (xa + 1.6, 19.2), (xa - 1.6, 19.2)], closed=True,
                          fc='#f6c8c4', ec='none', alpha=0.8))
    for k, yy in enumerate((21.4, 25.6, 29.8)):
        axA.plot([xa - 3.2 - 0.8 * k, xa + 3.2 + 0.8 * k], [yy, yy], color='#d4524c', lw=0.6, alpha=0.8)
    axA.add_patch(Circle((xa, 21.4), 0.95, fc=RED, ec=INK, lw=0.4, zorder=5))
    # cavity field envelope along the beam, its nodes ~310 nm apart as in the designs
    xx = np.linspace(x0 + s_ * 18, x0 + s_ * 50, 300)
    env = np.exp(-((xx - xa) / 9.0) ** 2)
    axA.plot(xx, YB + 1.8 * env * np.cos((xx - xa) * np.pi / (SA * 0.31)), color=BLUE, lw=0.6, alpha=0.9)
    axA.text((lo + hi) / 2, 13.2, f'node {name}', ha='center', va='top', fontsize=6)
    # pi pulse: a wavy arrow, drawn as a photon
    p0, p1 = np.array([xa - s_ * 8, 30.0]), np.array([xa - s_ * 1.4, 22.6])
    u = p1 - p0; Lw = np.hypot(*u); u /= Lw; nv = np.array([-u[1], u[0]])
    tt = np.linspace(0, 1, 200)[:, None]
    axA.plot(*(p0 + tt * (Lw - 1.2) * u + 0.6 * np.sin(6 * np.pi * tt) * nv).T, color=PURPLE, lw=0.6)
    axA.annotate('', xy=p1, xytext=p1 - 1.2 * u, arrowprops=dict(arrowstyle='-|>', lw=0.6, color=PURPLE, shrinkA=0))
    if not flip:                                    # the labels once, on node A
        axA.text(xa + 4.5, 32.0, '810-nm tweezer', ha='left', va='center', fontsize=6, color='#a3322b')
        axA.text(xa + 5.5, 23.4, '$^{87}$Rb', ha='left', va='center', fontsize=6, color=RED)
        axA.text(xa - 8.5, 31.0, 'π pulse', ha='center', va='bottom', fontsize=6, color=PURPLE)
    return x0 + s_ * L


FIB = BLUE
eA = node(4, False, 'A'); eB = node(179, True, 'B')


def bezier(p0, p1, p2, p3, n=80):
    t_ = np.linspace(0, 1, n)[:, None]
    return ((1 - t_) ** 3 * np.array(p0) + 3 * (1 - t_) ** 2 * t_ * np.array(p1) + 3 * (1 - t_) * t_ ** 2 * np.array(p2)
            + t_ ** 3 * np.array(p3))


# fibres to a 2x2 fused-fibre coupler: the inputs from the nodes above, the outputs to the detectors below
xc, yt, yb, g = 91.5, 12.0, 9.0, 0.32               # coupler centre, top and bottom of the fused section, half gap
for sgn, e, nm in ((-1, eA, 'D1'), (1, eB, 'D2')):
    xf = xc + sgn * g
    pin = bezier((e, YB), (e - sgn * 4, YB - 6), (xf, yt + 3), (xf, yt))     # below the time axis of b
    axA.plot(pin[:, 0], pin[:, 1], color=FIB, lw=0.9)
    axA.plot([xf, xf], [yt, yb], color=FIB, lw=0.9)
    xd, yd = xc + sgn * 9.5, 5.2
    pout = bezier((xf, yb), (xf, yb - 2.2), (xd - sgn * 3.5, yd + 1.6), (xd, yd))
    axA.plot(pout[:, 0], pout[:, 1], color=FIB, lw=0.9)
    # detector: flat face on the fibre end, facing the incoming fibre
    phi = np.degrees(np.arctan2(*(pout[-1] - pout[-4])[::-1]))
    axA.add_patch(Wedge((xd, yd), 2.4, phi - 90, phi + 90, fc=GREEN, ec=GREEN))
    axA.text(xd + sgn * 4.6, yd + 1.2, nm, ha='center', va='center', fontsize=6, color=GREEN)
axA.add_patch(FancyBboxPatch((xc - g - 0.9, yb), 2 * (g + 0.9), yt - yb, boxstyle='round,pad=0.25', fc='none', ec=INK,
                             lw=0.6))
axA.text(xc + g + 1.9, 0.5 * (yt + yb), '50:50', ha='left', va='center', fontsize=5.5)
label(axA, 'a', x=0.0, y=0.93)

# ── b: one excitation of one atom (design A's cloud-mean C and linewidth): pulse, photon, detector gate ─────────────────
t = np.array(TM['t_ps']); r = np.array(TM['rate']); r /= r.max(); tg = TM['gate_ps']
axT.axvspan(tg, 2000, color=GATE, lw=0, zorder=0)    # the detectors' window, in their colour
axT.fill_between(t, 0, TM['pulse'], color=PULSE, lw=0, zorder=1)
axT.fill_between(t[t <= tg], 0, r[t <= tg], color=INK, alpha=0.18, lw=0, zorder=2)
axT.plot(t, r, color=INK, lw=0.9, zorder=3)
axT.axvline(tg, color=GREEN, lw=0.6, zorder=4)
axT.text(tg + 40, 1.12, 'detectors on', va='bottom', ha='left', fontsize=5.5, color=GREEN)
axT.text(-110, 0.55, 'π pulse', ha='right', va='center', color=PURPLE, fontsize=5.5)
axT.text(900, 0.55, 'photon', ha='left', va='center', color=INK, fontsize=5.5)
axT.set_xlim(T0, 2000); axT.set_ylim(0, 1.08); axT.set_yticks([])
axT.set_xticks([0, 1000, 2000]); axT.set_xticklabels(['0', '1', '2'])
axT.set_xlabel('time after the pulse peak (ns)', labelpad=0.5, fontsize=6)
axT.tick_params(labelsize=5.5)
label(axT, 'b', x=-0.12, y=1.0)

# atoms drawn from the objective's thermal cloud, the same ones in c and d
rng = np.random.default_rng(1)
cp, cw = F['cloud_pos_um'], F['cloud_w']
pts = cp[rng.choice(len(cw), size=500, p=cw / cw.sum())]
sx, sy, sz = F['sigma_nm'] * 1e-3; zc = float(F['center_nm'][2]) * 1e-3
zxy = float(F['z_xy_um'])

# ── c: the plane y = 0 -- |E_sigma+| (mirrored across the slab mid-plane), the slab, the tweezer potential and its nodes ──────
x, z = F['x_um'], F['z_um']
ze0 = F['ze_um']; zmid = float(ze0[0] - 0.5 * (ze0[1] - ze0[0]))   # the slab mid-plane (the domain's symmetry plane)
E, ep = E_sig(F['C_xz']) / 1e3, F['eps_xz']
zm = 2 * zmid - z[::-1]; zem = 2 * zmid - F['ze_um'][::-1]
zz = np.concatenate([zm, z]); EE = np.concatenate([E[:, ::-1], E], axis=1)
ze = np.concatenate([zem, F['ze_um']]); PP = np.concatenate([ep[:, ::-1], ep], axis=1)
im = axC.pcolormesh(x, zz, EE.T, norm=norm, cmap='magma', shading='gouraud', rasterized=True)
# the slab from design A's geometry: at y = 0 the holes cut it into blocks with vertical walls; the top surface is z = 0,
# the mid-plane zmid
hx = sorted((xi - 0.5e-3 * a_, xi + 0.5e-3 * a_) for xi, a_ in zip(LAY['pos'], LAY['sx']))
for (_, l), (r_, _) in zip([(None, LX[0])] + hx, hx + [(LX[-1], None)]):
    if r_ > XL[0] and l < XL[1]:
        axC.add_patch(Rectangle((l, 2 * zmid), r_ - l, -2 * zmid, fc='#bfc3c9', ec='white', lw=0.4, alpha=0.92))
tx, ty, tz = F['tw_x_um'], F['tw_y_um'], F['tw_z_um']
U, depth = F['U_xz_uK'], float(F['depth_uK'])
cloud_contours(axC, tx, tz, U, (-0.8, 0.8, 0.05, 0.38))          # the trap between the surface node and the next one
# nodes of the tweezer standing wave on the beam axis (minima of |U| above the slab)
bx = float(F['tw_beam_xy_um'][0])
ua = np.abs(U[int(np.argmin(np.abs(tx - bx))), :])
above = (tz > -0.06) & (tz < ZL[1])      # the node at the surface and the ones above it
nodes = [tz[i] for i in range(1, len(tz) - 1) if above[i] and ua[i] < ua[i - 1] and ua[i] <= ua[i + 1]]
for zn in nodes:
    axC.axhline(zn, color=TW, lw=0.6, ls='--')
    axC.text(XL[1] - 0.03, zn + 0.012, 'tweezer node', color=TW, fontsize=5.5, ha='right', va='bottom',
             bbox=dict(boxstyle='round,pad=0.15', fc='black', alpha=0.55, lw=0))
axC.axhline(zxy, color='white', lw=0.5, ls=':')                    # the plane of panel d
axC.plot(pts[:, 0], pts[:, 2], ls='none', marker='.', ms=0.8, color='white', alpha=0.55, zorder=3)
axC.annotate(f'thermal cloud, 100 µK\n$\\sigma_x$ = {sx * 1e3:.0f} nm, $\\sigma_z$ = {sz * 1e3:.0f} nm',
             xy=(sx, zc), xytext=(0.62, 0.465), color='white', fontsize=6,
             arrowprops=dict(arrowstyle='-', lw=0.5, color='white'))
axC.text(XL[0] + 0.03, zmid, 'SiN slab', color=INK, fontsize=6, va='center')
axC.text(XL[0] + 0.03, ZL[1] - 0.02, '$y = 0$', color='white', fontsize=6.5, va='top')
axC.set_xlim(*XL); axC.set_ylim(*ZL); axC.set_aspect('equal')
axC.tick_params(labelbottom=False)
axC.set_ylabel('$z$ (µm)')
label(axC, 'c', x=-0.085, y=0.93)

# ── d: the plane z = z_xy through the trap -- |E_sigma+| (mirrored across y = 0), the beam and its holes below (layout),
#       the tweezer potential and the cloud ─────────────────────────────────────────────────────────────────────────────
y = F['y_um']; E = E_sig(F['C_xy']) / 1e3
yy = np.concatenate([-y[:0:-1], y]); EE = np.concatenate([E[:, :0:-1], E], axis=1)
axD.pcolormesh(x, yy, EE.T, norm=norm, cmap='magma', shading='gouraud', rasterized=True)
xl, wl = np.array(LAY['x']), np.array(LAY['w_half_nm']) * 1e-3
for sg in (-1, 1):
    axD.plot(xl, sg * wl, color='white', lw=0.4, alpha=0.75)
for xi, a_, b_ in zip(LAY['pos'], LAY['sx'], LAY['sy']):
    axD.add_patch(Ellipse((xi, 0), a_ * 1e-3, b_ * 1e-3, fc='none', ec='white', lw=0.4, alpha=0.75))
cloud_contours(axD, tx, ty, F['U_xy_uK'], (-0.8, 0.8, -0.4, 0.4))
axD.plot(pts[:, 0], pts[:, 1], ls='none', marker='.', ms=0.8, color='white', alpha=0.55, zorder=3)
axD.text(XL[0] + 0.03, YL[1] - 0.02, f'$z$ = {zxy * 1e3:.0f} nm', color='white', fontsize=6.5, va='top')
axD.set_xlim(*XL); axD.set_ylim(*YL); axD.set_aspect('equal')
axD.set_xlabel('$x$ (µm)'); axD.set_ylabel('$y$ (µm)')
label(axD, 'd', x=-0.085, y=0.93)
for ax in (axC, axD):
    for sp in ax.spines.values():
        sp.set_visible(True)
cb = fig.colorbar(im, cax=cax, ticks=[3, 10, 30, 100])
cb.ax.set_yticklabels(['3', '10', '30', '100'])
cb.ax.minorticks_off()
cb.set_label('Field amplitude $|E_{\\sigma^+}|$ (kV/m)', fontsize=6.5); cb.ax.tick_params(labelsize=6)
save(fig, 'fig1_node')
