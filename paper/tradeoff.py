"""Fig. S2: the edge-bias tolerance of the designs that maximize the rate at a visibility threshold (A-C, a) and of
those that maximize the visibility at a fixed rate (D-F, b), each with the hand-tuned cut it started from (dashed, in
the design's colour): each target after each biased structure is tuned back onto the D2 line (needs hs.json from hs.py
and fab_hs.json from fab_hs.py).

    python tradeoff.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np

from style import COL, HAND_LS, HERE, INK, MK, MM, data, label, save, setup

setup()
D = data()
DES, HAND = D['designs'], D['hand']
FP = HERE / 'fab_hs.json'
F = json.loads(FP.read_text()) if FP.exists() else {}
RATE = {1e4: '$10^{4}$', 5e4: '$5\\times10^{4}$', 1e5: '$10^{5}$'}     # R0 (s^-1)
bs = (-2, 0, 2)


def frame():
    fig = plt.figure(figsize=(89 * MM, 80 * MM))
    return fig, fig.add_axes([0.16, 0.60, 0.81, 0.36]), fig.add_axes([0.16, 0.12, 0.81, 0.36])


def bias(ax, n, key, val, off):
    """The target of design n at each bias (solid) and of the cut it started from (dashed, open markers)."""
    out = []
    for name, ls, filled in ((DES[n]['partner'], HAND_LS, False), (n, '-', True)):
        c = F.get(name, {})
        if not all(str(b) in c for b in bs):
            out.append(None)
            continue
        y = [val(c[str(b)][key]) for b in bs]
        ax.plot([b + off for b in bs], y, color=COL[n], marker=MK[n], ms=3.4, lw=0.8, ls=ls, mec=COL[n] if not filled
                else INK, mfc=COL[n] if filled else 'white', mew=0.3 if filled else 0.6, clip_on=False, zorder=4)
        out.append(y)
    return out


def bias_axis(ax):
    ax.set_xticks(bs); ax.set_xlim(-2.5, 2.5)
    ax.set_xlabel('edge bias $b$ (nm), after thermal tuning')


fig, axa, axb = frame()
# a: A-C, the rate at each threshold
for k, n in enumerate('ABC'):
    vt = DES[n]['target']
    ys = bias(axa, n, 'R_at', lambda x, vt=vt: x[str(vt)]['R_k'], (k - 1) * 0.07)
    if ys[1]:
        up = n != 'B'                                        # B's label below its line, clear of C's start
        axa.annotate(f'{n} at $\\bar V \\geq {vt}$', (-1.0, 0.5 * (ys[1][0] + ys[1][1])), xytext=(0, 3 if up else -3),
                     textcoords='offset points', ha='center', va='bottom' if up else 'top', fontsize=6, color=INK)
bias_axis(axa); axa.set_ylim(0, 88)
axa.set_ylabel('$R$ at the threshold\n(10$^3$ s$^{-1}$)')
label(axa, 'a', x=-0.17, y=1.0)

# b: D-F, 1 - Vbar at each rate
top = 0.3
for k, n in enumerate('DEF'):
    rf = DES[n]['target']
    ys = bias(axb, n, 'V_at', lambda x, rf=rf: np.nan if x[f'{rf:.0e}']['V'] is None else 1 - x[f'{rf:.0e}']['V'],
              (k - 1) * 0.07)
    if ys[1]:
        axb.annotate(f'{n} at {RATE[rf]} s$^{{-1}}$', (-1.0, np.sqrt(ys[1][0] * ys[1][1])), xytext=(0, -3),
                     textcoords='offset points', ha='center', va='top', fontsize=6, color=INK)     # below: the start lies above
    for y, filled in zip(ys, (False, True)):           # a corner that cannot reach R0: an arrow at the top edge
        for b, yb in zip(bs, y or []):
            if np.isnan(yb):
                axb.annotate('', (b + (k - 1) * 0.07, top), xytext=(0, -12), textcoords='offset points',
                             arrowprops=dict(arrowstyle='-|>', color=COL[n], lw=0.9, mutation_scale=7),
                             annotation_clip=False, zorder=4)
axb.set_yscale('log'); axb.set_ylim(3e-3, top)
bias_axis(axb)
axb.set_ylabel('$1-\\bar V$ at $R_0$')
label(axb, 'b', x=-0.17, y=1.0)
save(fig, 'figS2_fab')
