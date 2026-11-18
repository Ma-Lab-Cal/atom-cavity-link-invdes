"""Fig. S1: the design rule against the exact objective, the designs with the hand-tuned cuts they started from (open
markers) in (b) and (c) (needs fig5.json from fig5_data.py and ../hs.json from hs.py).

    python fig5.py
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from style import COL, INK, MK, MM, MUTED, data, label, save, setup  # noqa: E402

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / 'fig5.json').read_text())
HS = data()
DES, HAND = HS['designs'], HS['hand']
setup()
fig = plt.figure(figsize=(183 * MM, 62 * MM))
ax = [fig.add_axes([0.075, 0.18, 0.25, 0.74]), fig.add_axes([0.41, 0.18, 0.25, 0.74]),
      fig.add_axes([0.745, 0.18, 0.25, 0.74])]

# a: rate at the threshold along each design's cooperativity scale; circles: the designs; triangles: C* of Eq. (S9)
# with the gate factor
for n in ('A', 'B', 'C'):
    a = D['a'][n]; C = np.array(a['C']); Re = np.array(a['R_exact']) / 1e3; Rr = np.array(a['R_rule']) / 1e3
    ax[0].plot(C[Re > 0], Re[Re > 0], color=COL[n], lw=1.1)
    ax[0].plot(C[Rr > 0], Rr[Rr > 0], color=COL[n], lw=0.9, ls=(0, (2.5, 1.5)))
    Rd = np.interp(np.log(a['C_mean']), np.log(C), Re)
    ax[0].plot(a['C_mean'], Rd, MK[n], ms=3.8, color=COL[n], mec=INK, mew=0.5, zorder=6)
    ax[0].annotate(f"{n}: $\\bar V \\geq {a['V_th']}$", (a['C_mean'], Rd), xytext=(0, 5), textcoords='offset points',
                   ha='center', va='bottom', fontsize=6, color=COL[n])
    cs = D['C_star'][str(a['V_th'])]
    ax[0].plot(cs, 0, '^', ms=4.2, color=COL[n], mec=INK, mew=0.4, clip_on=False, zorder=7)
ax[0].plot([], [], color=MUTED, lw=1.1, label='full model')
ax[0].plot([], [], color=MUTED, lw=0.9, ls=(0, (2.5, 1.5)), label='reduced model')
ax[0].set_xscale('log'); ax[0].set_xlim(0.45, 14); ax[0].set_ylim(0, 84)
ax[0].set_xticks([0.5, 1, 2, 5, 10]); ax[0].set_xticklabels(['0.5', '1', '2', '5', '10'])
ax[0].set_xlabel('mean cooperativity $\\langle C\\rangle$'); ax[0].set_ylabel('$R$ at the threshold (10$^3$ s$^{-1}$)')
ax[0].legend(loc='lower right', handlelength=1.8, fontsize=6)
label(ax[0], 'a', x=-0.27, y=1.0)

# b: visibility ceiling against the mean C of the coincidences at zero delay
L = D['b']['line']
ax[1].plot(L['C'], 1 - np.array(L['V']), color=MUTED, lw=1.0)
ax[1].text(0.12, 3.9e-3, 'reduced model, uniform $C$', fontsize=6, color=MUTED, va='bottom')
for n in DES:                                                # each design and, open, the cut it started from
    hb, b = D['b'][DES[n]['partner']], D['b'][n]
    ax[1].plot(hb['C_tilde'], 1 - hb['V0'], MK[n], ms=4.0, mfc='white', mec=COL[n], mew=0.7, zorder=5)
    ax[1].plot(b['C_tilde'], 1 - b['V0'], MK[n], ms=4.0, color=COL[n], mec=INK, mew=0.5, zorder=6)
    ax[1].annotate(n, (b['C_tilde'], 1 - b['V0']), xytext=(-5, 1) if n in 'ABCD' else (5, -2),
                   textcoords='offset points', ha='right' if n in 'ABCD' else 'left', va='bottom' if n in 'ABCD' else 'top',
                   fontsize=6.5, color=COL[n])
for vt in (0.99, 0.97, 0.95):
    ax[1].axhline(1 - vt, color=MUTED, lw=0.5, ls=':')
    ax[1].text(0.11, (1 - vt) * 1.08, f'$\\bar V = {vt}$', fontsize=5.8, color=MUTED, va='bottom')
ax[1].set_xscale('log'); ax[1].set_yscale('log'); ax[1].set_xlim(0.1, 100); ax[1].set_ylim(2e-3, 0.2)
ax[1].plot([], [], 'o', ms=4.0, mfc='white', mec=MUTED, mew=0.7, label='hand-tuned start')
ax[1].legend(loc='lower right', handlelength=1.0, fontsize=6)
ax[1].set_xlabel('mean $C$ of the coincidences, $\\tilde C$'); ax[1].set_ylabel('$1-\\bar V(0)$')
label(ax[1], 'b', x=-0.27, y=1.0)

# c: highest visibility at a fixed rate from the reduced model on the C shapes of A-C; the designs at their targets
for n in ('A', 'B', 'C'):
    c = D['c'][n]
    ax[2].plot(np.array(c['R']) / 1e3, 1 - np.array(c['V']), color=COL[n], lw=0.8, ls=(0, (2.5, 1.5)))
for n, d in DES.items():                                      # each design at its target and, open, its start there
    h = HAND[d['partner']]
    if d['kind'] == 'V':
        vt = d['target']
        pts = ((h['R_at'][str(vt)]['R_k'], 1 - vt), (d['R_at'][str(vt)]['R_k'], 1 - vt))
        lab = f'{n} (max $R$)'
    else:
        rf, key = d['target'], f"{d['target']:.0e}"
        pts = ((rf / 1e3, 1 - h['V_at'][key]['V']), (rf / 1e3, 1 - d['V_at'][key]['V']))
        lab = f'{n} (max $\\bar V$)'
    ax[2].plot(*pts[0], MK[n], ms=4.0, mfc='white', mec=COL[n], mew=0.7, zorder=5, clip_on=False)
    ax[2].plot(*pts[1], MK[n], ms=4.0, color=COL[n], mec=INK, mew=0.5, zorder=6, label=lab, clip_on=False)
ax[2].plot([], [], color=MUTED, lw=0.8, ls=(0, (2.5, 1.5)), label='reduced model')
ax[2].set_xscale('log'); ax[2].set_yscale('log'); ax[2].set_xlim(1, 110); ax[2].set_ylim(3e-3, 0.3)
ax[2].set_xticks([1, 3, 10, 30, 100]); ax[2].set_xticklabels(['1', '3', '10', '30', '100'])
ax[2].set_xlabel('pair rate $R$ (10$^3$ s$^{-1}$)'); ax[2].set_ylabel('lowest $1-\\bar V$ at this rate')
ax[2].legend(loc='upper left', handlelength=1.4, fontsize=6)
label(ax[2], 'c', x=-0.27, y=1.0)
save(fig, 'figS1_rule')
