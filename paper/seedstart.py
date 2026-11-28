"""Fig. S3 (Supplement 1, Section S8): the six optimizations started from the uncut 66-period cavity (designs A'-F',
hs.json['uncut'] from hs.py) against the designs of the main text (hs.json['designs']). (a) A'-C' per iteration, (b) their visibility-rate fronts, (c) D'-F' per
iteration, (d) their fronts; the main-text designs dotted. Fig. S4: the fronts of A'-F' (solid)
against the hand-tuned cuts of the main text (dashed), as in Figs. 2c and 3c. Prints the rows of Table S5.

    python seedstart.py
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from style import COL, HAND_LS, INK, MK, MM, MUTED, data, label, save, setup

setup()
D = data()
DES, HAND = D['designs'], D['hand']
U = D['uncut']
# the uncut-cavity run of each design's target: (trajectory, its design: front R, Vbest, R_at, V_at, fom)
S = {n: (U[n]['traj'], U[n]) for n in 'ABCDEF'}
PR = '′'                                       # prime: A', ...
MAIN_LS = (0, (1.0, 1.2))                           # the main-text designs: dotted
RATE = {1e4: '$10^{4}$', 5e4: '$5\\times10^{4}$', 1e5: '$10^{5}$'}     # R0 (s^-1)
FAINT = '#d4d4d4'


def runs(ax, names, val, keep=lambda r: True):
    """Each uncut-cavity run over its accepted iterates that pass keep (solid), the final value of the main-text
    design (dotted)."""
    for n in names:
        rows = [r for r in S[n][0] if keep(r)]
        it = np.array([r['it'] for r in rows]); y = np.array([val(r) for r in rows])
        ax.axhline(val(DES[n]['traj'][-1]), color=COL[n], lw=0.7, ls=MAIN_LS)
        ax.plot(it, y, color=COL[n], lw=0.9, label=lab(n))
        ax.plot([it[-1]], [y[-1]], marker=MK[n], ms=3.0, color=COL[n], mec=INK, mew=0.45, zorder=6)
    ax.set_xlim(-4, 200); ax.set_xlabel('iteration', labelpad=1.0)


def front(ax, names, at):
    """Visibility versus pair rate at the best window: uncut-cavity run (solid, filled marker at its target) and the
    main-text design (dotted, open marker); faint lines across the panel at the targets."""
    for n in names:
        s = S[n][1]
        ax.plot(np.array(DES[n]['R']) / 1e3, DES[n]['Vbest'], color=COL[n], lw=0.9, ls=MAIN_LS, zorder=2)
        ax.plot(np.array(s['R']) / 1e3, s['Vbest'], color=COL[n], lw=0.9, zorder=3, label=lab(n))
        (xs, ys), (xm, ym) = at(n, s), at(n, DES[n])
        ax.plot(xm, ym, MK[n], ms=3.6, mfc='white', mec=COL[n], mew=0.7, zorder=6, clip_on=False)
        ax.plot(xs, ys, MK[n], ms=3.8, color=COL[n], mec=INK, mew=0.5, zorder=7, clip_on=False)
    ax.set_xlabel('pair rate $R$ (10$^3$ s$^{-1}$)', labelpad=1.0)
    ax.set_ylabel('visibility $\\bar V$ (best window)', labelpad=1.5)


def lab(n):
    t = DES[n]['target']
    return f'{n}{PR}: $\\bar V \\geq {t}$' if n in 'ABC' else f'{n}{PR}: {RATE[t]} s$^{{-1}}$'


def legend(ax, **kw):
    h = ax.get_legend_handles_labels()[0] + [Line2D([], [], color=MUTED, lw=0.9, ls=MAIN_LS, label='main text')]
    ax.legend(handles=h, handlelength=1.8, fontsize=5.5, borderaxespad=0.2, labelspacing=0.25, **kw)


def at_rate(n, d):
    """(R, V) of design dict d at the threshold of n (in 1e3 s^-1)."""
    vt = DES[n]['target']
    return d['R_at'][str(vt)]['R_k'], vt


def at_vis(n, d):
    """(R0, V) of design dict d at the target rate of n."""
    rf = DES[n]['target']
    return rf / 1e3, d['V_at'][f'{rf:.0e}']['V']


H = 52.0
fig = plt.figure(figsize=(183 * MM, H * MM))
ax = [fig.add_axes([(12.5 + 45.0 * k) / 183, 9.0 / H, 31.5 / 183, (H - 13.0) / H]) for k in range(4)]

runs(ax[0], 'ABC', lambda r: r['R'])
ax[0].set_ylim(0, 80); ax[0].set_ylabel('$R$ at the threshold (10$^3$ s$^{-1}$)', labelpad=1.5)
legend(ax[0], loc='center right', bbox_to_anchor=(1.0, 0.46))

for n in 'ABC':
    ax[1].axhline(DES[n]['target'], color=FAINT, lw=0.5, zorder=1)
front(ax[1], 'ABC', at_rate)
ax[1].set(xlim=(0, 78), ylim=(0.943, 0.995))
legend(ax[1], loc='lower left')

runs(ax[2], 'DEF', lambda r: 1 - r['V'], lambda r: r['feasible'])     # at the paper's eta_fib F' starts below R0
ax[2].set_yscale('log'); ax[2].set_ylim(3e-3, 1.0); ax[2].set_ylabel('$1-\\bar V$ at the target rate', labelpad=1.5)
legend(ax[2], loc='upper right')

for n in 'DEF':
    ax[3].axvline(DES[n]['target'] / 1e3, color=FAINT, lw=0.5, zorder=1)
front(ax[3], 'DEF', at_vis)
ax[3].set(xlim=(0, 104), ylim=(0.86, 0.997))
legend(ax[3], loc='lower left')

for a, s in zip(ax, 'abcd'):
    label(a, s, x=-0.30, y=1.0)
save(fig, 'figS3_seedstart')



def vs_hand(ax, names, at, at_cut, show):
    """Fig. S4: front of each uncut-cavity design (solid, filled marker at its target) and of the hand-tuned baseline
    for the same target (dashed, open circle at the target where it lies inside the panel); faint lines at the
    targets."""
    for n in names:
        s, h = S[n][1], HAND[DES[n]['partner']]
        ax.plot(np.array(h['R']) / 1e3, h['Vbest'], color=COL[n], lw=0.9, ls=HAND_LS, zorder=2)
        ax.plot(np.array(s['R']) / 1e3, s['Vbest'], color=COL[n], lw=0.9, zorder=3, label=lab(n))
        x, y = at_cut(n, h)
        if show(y):
            ax.plot(x, y, 'o', ms=3.4, mfc='none', mec=COL[n], mew=0.8, zorder=7, clip_on=False)
        x, y = at(n, s)
        ax.plot(x, y, MK[n], ms=3.8, color=COL[n], mec=INK, mew=0.5, zorder=6, clip_on=False)
    ax.set_xlabel('pair rate $R$ (10$^3$ s$^{-1}$)', labelpad=1.0)
    ax.set_ylabel('visibility $\\bar V$ (best window)', labelpad=1.5)
    h = ax.get_legend_handles_labels()[0] + [Line2D([], [], color=MUTED, lw=0.9, ls=HAND_LS, marker='o', ms=3.0,
                                                    mfc='white', mec=MUTED, mew=0.7, label='hand-tuned')]
    ax.legend(handles=h, loc='lower left', handlelength=1.8, fontsize=5.5, borderaxespad=0.2, labelspacing=0.25)


fig = plt.figure(figsize=(89 * MM, 80 * MM))
axa, axb = fig.add_axes([0.16, 0.60, 0.81, 0.36]), fig.add_axes([0.16, 0.12, 0.81, 0.36])
for n in 'ABC':
    axa.axhline(DES[n]['target'], color=FAINT, lw=0.5, zorder=1)
vs_hand(axa, 'ABC', at_rate, at_rate, lambda y: True)
axa.set(xlim=(0, 78), ylim=(0.943, 0.995))
for n in 'DEF':
    axb.axvline(DES[n]['target'] / 1e3, color=FAINT, lw=0.5, zorder=1)
vs_hand(axb, 'DEF', at_vis, at_vis, lambda y: y >= 0.86)
axb.set(xlim=(0, 104), ylim=(0.86, 0.997))
label(axa, 'a', x=-0.17, y=1.0); label(axb, 'b', x=-0.17, y=1.0)
save(fig, 'figS4_seedstart_hand')

# Table S5: the uncut cavity, A'-F' (value at the target from the uncut start, from the hand-tuned start, of the cut)
seed = U['seed']['fom']
print(f"uncut: Q {seed['Q']:.0f} beta {seed['beta']:.3f} <C> {seed['C_mean']:.2f} q {100 * seed['q']:.2f}% "
      f"Vmax {seed['V_max']:.4f}")
for n in 'ABCDEF':
    f = S[n][1]['fom']
    if n in 'ABC':
        vt = str(DES[n]['target'])
        v = (S[n][1]['R_at'][vt]['R_k'], DES[n]['R_at'][vt]['R_k'], HAND[DES[n]['partner']]['R_at'][vt]['R_k'])
    else:
        k = f"{DES[n]['target']:.0e}"
        v = (S[n][1]['V_at'][k]['V'], DES[n]['V_at'][k]['V'], HAND[DES[n]['partner']]['V_at'][k]['V'])
    print(f"{n}': Q {f['Q']:.0f} beta {f['beta']:.3f} <C> {f['C_mean']:.2f} sigma_C/<C> {f['sigma_r']:.2f} "
          f"iters {S[n][0][-1]['it']}  "
          f"uncut/main/cut {v[0]:.5g} {v[1]:.5g} {v[2]:.5g}  ratio to main {v[0] / v[1]:.4f}")
