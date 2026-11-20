"""Figs. 2 and 3: the designs for a visibility threshold (A-C, Fig. 2) and for a fixed pair rate (D-F, Fig. 3), each
beside its hand-tuned baseline (dashed, in the design's colour; the cut its run started from, except for F: registry.
BASELINE): (a) top views to scale and aligned, within 7 um of the trap, (b) the runs (each run's own objective over the
accepted iterates that reach the target; dashed: the baseline),
(c) the visibility-rate trade-off, taking at each rate the best window up to 30 ns (axis limits cut to the design
targets; open circles: the baselines at the same target; faint lines across the panel at the targets), (d, e) hole axes along the beam (x) and across it (y), (f) lattice
pitch and (g) beam width along the beam, in a 2 x 2 grid (needs hs.json from hs.py).

    python designs.py
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse

from style import COL, HAND_LS, INK, MK, MM, MUTED, data, label, save, setup

setup()
D = data()
DES, HAND = D['designs'], D['hand']
G = {n: d['layout'] for n, d in DES.items()}
G.update({k: h['layout'] for k, h in HAND.items()})
P = {k: np.array(g['pos']) for k, g in G.items()}   # x = 0 at the trap, the same for every device
XF = (min(p.min() for p in P.values()) - 0.6, max(p.max() for p in P.values()) + 0.6)   # d-g: the whole beam (um)
XB = (-7.0, 7.0)                                    # panel a: x range (um), about the trap
PAIR, GAP = 2.05, 0.75                              # panel a (um): from pair to pair, and cut to design within a pair
YB = (-2 * PAIR - GAP - 0.45, 0.75)
AX = [min(min(g['sx']), min(g['sy'])) for g in G.values()] + [max(max(g['sx']), max(g['sy'])) for g in G.values()]
YAX = (np.floor(min(AX) / 10) * 10 - 5, np.ceil(max(AX) / 10) * 10 + 5)   # one hole-axis range for (c), (d), both figures
RATE = {1e4: '$10^{4}$', 5e4: '$5\\times10^{4}$', 1e5: '$10^{5}$'}     # R0 (s^-1)
FAINT = '#d4d4d4'                                   # panel c: the targets, across the panel
H = 111                                             # figure height (mm); the axes below are placed in mm


def strip(ax, key, y0, col, hand):
    """One device seen from above: beam edges and holes; a hand-tuned cut dashed and unfilled."""
    g = G[key]
    x = np.array(g['x']); w = np.array(g['w_half_nm']) * 1e-3
    p = P[key]; sx = np.array(g['sx']) * 1e-3; sy = np.array(g['sy']) * 1e-3
    m = (x >= XB[0]) & (x <= XB[1])
    if not hand:
        ax.fill_between(x[m], y0 - w[m], y0 + w[m], color=col, alpha=0.25, lw=0)
    for s in (1, -1):
        ax.plot(x[m], y0 + s * w[m], color=col, lw=0.5 if hand else 0.4, ls=HAND_LS if hand else '-')
    for xi, a_, b_ in zip(p, sx, sy):
        ax.add_patch(Ellipse((xi, y0), a_, b_, fc='white', ec=col, lw=0.25))
    ax.plot([0], [y0], marker='o', ms=1.6, color='#c0392b', mec=INK, mew=0.25, zorder=5)


def figure(names, runs, trade, out):
    fig = plt.figure(figsize=(183 * MM, H * MM))
    top = H - 3.0
    wB = 110.0                                      # panel a width (mm); its height follows from the true scale
    hB = wB * (YB[1] - YB[0]) / (XB[1] - XB[0])
    axB = fig.add_axes([14.0 / 183, (top - hB) / H, wB / 183, hB / H])
    axR = fig.add_axes([141.0 / 183, (top - hB) / H, 39.0 / 183, (hB - 3.0) / H])
    # bottom row: c (trade-off) at the left, d-g (geometry) in a 2 x 2 grid that shares x
    y0, hg, gy = 9.0, 18.0, 3.5                     # bottom margin, height of a geometry panel, gap between its rows (mm)
    axT = fig.add_axes([15.0 / 183, y0 / H, 41.0 / 183, (2 * hg + gy) / H])
    axC = [fig.add_axes([(69.0 + 62.0 * (k % 2)) / 183, (y0 + (1 - k // 2) * (hg + gy)) / H, 48.0 / 183, hg / H])
           for k in range(4)]

    # a: each design below its hand-tuned baseline, to scale and aligned
    for i, n in enumerate(names):
        col, hk = COL[n], DES[n]['partner']
        for key, y0_, hand in ((hk, -i * PAIR, True), (n, -i * PAIR - GAP, False)):
            strip(axB, key, y0_, col, hand)
            axB.text(XB[0] - 0.3, y0_, 'hand-tuned' if hand else n, va='center', ha='right',
                     fontsize=5.5 if hand else 6.5, color=col, clip_on=False)
    axB.annotate('to waveguide', xy=(XB[0] + 0.1, 0.48), xytext=(XB[0] + 1.9, 0.48), va='center', ha='left',
                 fontsize=6, color=MUTED, arrowprops=dict(arrowstyle='-|>', lw=0.6, color=MUTED))
    axB.set_xlim(*XB); axB.set_ylim(*YB); axB.set_aspect('equal')
    axB.set_yticks([]); axB.set_xlabel('$x$ (µm)', labelpad=1.0)
    label(axB, 'a', x=-0.085, y=1.0)

    runs(axR, names)
    label(axR, 'b', x=-0.34, y=1.0)

    trade(axT, names)
    label(axT, 'c', x=-0.30, y=1.0)

    # d-g: hole axes along x and along y, pitch and beam width along the beam; the cuts first, longest first
    XL = (XF[0] + 0.3, XF[1] - 0.3)
    order = sorted(((DES[n]['partner'], COL[n], True) for n in names), key=lambda t: P[t[0]].min())
    for key, col, hand in order + [(n, COL[n], False) for n in names]:
        g = G[key]; p = P[key]
        kw = dict(color=col, lw=0.6, ls=HAND_LS) if hand else dict(color=col, lw=0.35, marker='o', ms=1.2, mew=0.35)
        for ax, s in ((axC[0], np.array(g['sx'])), (axC[1], np.array(g['sy']))):
            ax.plot(p, s, **kw)
        # pitch: centre-to-centre distance of neighbouring holes, at their midpoint
        axC[2].plot(0.5 * (p[1:] + p[:-1]), np.diff(p) * 1e3, **kw)
        x = np.array(g['x']); m = (x >= p.min()) & (x <= p.max())
        axC[3].plot(x[m], 2 * np.array(g['w_half_nm'])[m], color=col, lw=0.6 if hand else 0.8,
                    ls=HAND_LS if hand else '-')
    for k, (ax, yl, lab) in enumerate(zip(axC, ('$x$ axis (nm)', '$y$ axis (nm)', 'pitch (nm)', 'width (nm)'), 'defg')):
        ax.set_xlim(*XL); ax.set_ylabel(yl, labelpad=1.5)
        if k < 2:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel('$x$ (µm)', labelpad=1.0)
        ax.axvline(0, color=MUTED, lw=0.4, ls=':')                  # the trap
        label(ax, lab, x=-0.25, y=0.98)
    for ax in axC[:2]:
        ax.set_ylim(*YAX)
    save(fig, out)


def trade_rate(ax, names):
    """Fig. 2c: visibility versus pair rate for A-C (solid) and their starts (dashed); markers: the targets, open circles:
    the starts at the same threshold; faint lines across the panel at the thresholds."""
    for n in names:
        vt = DES[n]['target']
        ax.axhline(vt, color=FAINT, lw=0.5, zorder=1)
        trade_curves(ax, n)
        start_mark(ax, n, HAND[DES[n]['partner']]['R_at'][str(vt)]['R_k'], vt)
        ax.plot([], [], color=COL[n], label=f'{n}: $\\bar V \\geq {vt}$')
        ax.plot(DES[n]['R_at'][str(vt)]['R_k'], vt, MK[n], ms=3.8, color=COL[n], mec=INK, mew=0.5, zorder=6,
                clip_on=False)
    trade_axes(ax, (0, 78), (0.943, 0.995), 'max $R$ at')


def trade_vis(ax, names):
    """Fig. 3c: the same for D-F; markers: the targets, open circles: the baselines at the same rate (F's baseline
    reaches 10^5 s^-1 only below the plotted range); faint lines across the panel at the target rates."""
    for n in names:
        rf = DES[n]['target']
        ax.axvline(rf / 1e3, color=FAINT, lw=0.5, zorder=1)
        trade_curves(ax, n)
        v = HAND[DES[n]['partner']]['V_at'][f'{rf:.0e}']['V']
        if v is not None and v >= 0.86:
            start_mark(ax, n, rf / 1e3, v)
        ax.plot([], [], color=COL[n], label=f'{n}: {RATE[rf]} s$^{{-1}}$')
        ax.plot(rf / 1e3, DES[n]['V_at'][f'{rf:.0e}']['V'], MK[n], ms=4.0, color=COL[n], mec=INK, mew=0.5, zorder=6,
                clip_on=False)
    trade_axes(ax, (0, 104), (0.86, 0.997), 'max $\\bar V$ at $R_0$ =', 'hand-tuned baseline')   # F did not start there


def trade_curves(ax, n):
    """Design n (solid) and its baseline (dashed): visibility versus pair rate at the best window."""
    h = HAND[DES[n]['partner']]
    ax.plot(np.array(h['R']) / 1e3, h['Vbest'], color=COL[n], lw=0.9, ls=HAND_LS, zorder=2)
    ax.plot(np.array(DES[n]['R']) / 1e3, DES[n]['Vbest'], color=COL[n], zorder=3)


def start_mark(ax, n, x, y):
    """Open circle on the dashed curve of design n's baseline at the target."""
    ax.plot(x, y, 'o', ms=3.4, mfc='none', mec=COL[n], mew=0.8, zorder=7, clip_on=False)   # above the target marker


def trade_axes(ax, xl, yl, title, leg='hand-tuned start'):
    ax.set(xlim=xl, ylim=yl)
    ax.set_xlabel('pair rate $R$ (10$^3$ s$^{-1}$)', labelpad=1.0)
    ax.set_ylabel('visibility $\\bar V$ (best window)', labelpad=1.5)
    h = ax.get_legend_handles_labels()[0] + [Line2D([], [], color=MUTED, lw=0.9, ls=HAND_LS, marker='o', ms=3.0,
                                                    mfc='white', mec=MUTED, mew=0.7, label=leg)]
    ax.legend(handles=h, loc='lower left', handlelength=1.8, borderaxespad=0.2, fontsize=5.5, title=title,
              title_fontsize=5.5, labelspacing=0.25)


def runs_rate(ax, names):
    """Fig. 2b: the pair rate at each run's threshold over the accepted iterates; dashed: the baseline."""
    for n in names:
        d = DES[n]; col = COL[n]; vt = d['target']
        rows = d['traj']
        it = np.array([r['it'] for r in rows]); R = np.array([r['R'] for r in rows])
        ax.axhline(HAND[d['partner']]['R_at'][str(vt)]['R_k'], color=col, lw=0.6, ls=HAND_LS)
        ax.plot(it, R, color=col, lw=0.9, label=f'{n}: $\\bar V \\geq {vt}$')
        ax.plot([it[-1]], [R[-1]], marker=MK[n], ms=3.0, color=col, mec=INK, mew=0.45, zorder=6)
    ax.set_xlim(-2, 205); ax.set_ylim(0, 80)
    ax.set_xlabel('iteration', labelpad=1.0); ax.set_ylabel('$R$ at the threshold (10$^3$ s$^{-1}$)', labelpad=1.5)
    ax.legend(loc='center right', bbox_to_anchor=(1.02, 0.43), handlelength=1.1, fontsize=5.5, borderaxespad=0.1,
              labelspacing=0.25)


def runs_vis(ax, names):
    """Fig. 3b: 1 - Vbar at each run's rate over the accepted iterates that reach it (at the paper's eta_fib the
    first iterates of F do not); dashed: the baseline."""
    for n in names:
        d = DES[n]; col = COL[n]; rf = d['target']
        rows = [r for r in d['traj'] if r['feasible']]
        it = np.array([r['it'] for r in rows]); y = 1 - np.array([r['V'] for r in rows])
        ax.axhline(1 - HAND[d['partner']]['V_at'][f'{rf:.0e}']['V'], color=col, lw=0.6, ls=HAND_LS)
        ax.plot(it, y, color=col, lw=0.9, label=f'{n}: $R_0$ = {RATE[rf]} s$^{{-1}}$')
        ax.plot([it[-1]], [y[-1]], marker=MK[n], ms=3.2, color=col, mec=INK, mew=0.45, zorder=6)
    ax.set_yscale('log'); ax.set_xlim(-2, max(r['it'] for n in names for r in DES[n]['traj']) + 8)
    ax.set_ylim(5e-4, 0.3)
    ax.set_xlabel('iteration', labelpad=1.0); ax.set_ylabel('$1-\\bar V$ at the target rate', labelpad=1.5)
    ax.legend(loc='lower right', bbox_to_anchor=(1.02, 0.0), handlelength=1.1, fontsize=5.5, borderaxespad=0.1,
              labelspacing=0.25)


figure(('A', 'B', 'C'), runs_rate, trade_rate, 'fig2_designs')
if all(n in DES for n in 'DEF'):
    figure(('D', 'E', 'F'), runs_vis, trade_vis, 'fig3_fixed_rate_designs')
