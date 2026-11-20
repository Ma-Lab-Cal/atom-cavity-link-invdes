"""LaTeX rows of the paper's tables and the numbers quoted in the text, for designs A-F and the hand-tuned cuts they
start from -> out/tables.tex (also printed).

Main text: Table 1 (each design beside its start). Supplement: Table S1 (the reduced model, with the starts), S2
(Barrett-Kok), S3 (1-degree tilt); also the C* ladder behind Table S1's C* column and the rows of the whole cut family,
which are not tables of the paper (Table S4 is printed by seedstart.py). Reads hs.json, rule/rule.json,
rule/fixed_rate_scale.json, rule/fig5.json, rule/cstar_ladder.json, bk_check.json, hand/pairs.json and
polarization/pol.json (run their scripts first; fab_hs.json for the etch-bias numbers).

    python paper_tables.py
"""
import json
import math
from pathlib import Path

from registry import DES, partner

HERE = Path(__file__).resolve().parent
J = lambda p: json.loads((HERE / p).read_text())
HS = J('hs.json')
D, H = HS['designs'], HS['hand']
RULE, FRS, F5 = J('rule/rule.json')['designs'], J('rule/fixed_rate_scale.json'), J('rule/fig5.json')['b']
LAD, BK, PAIRS, POL = J('rule/cstar_ladder.json'), J('bk_check.json'), J('hand/pairs.json'), J('polarization/pol.json')
FAB = J('fab_hs.json') if (HERE / 'fab_hs.json').exists() else {}
NAMES = tuple(DES)
TKEY = {n: (f"{D[n]['target']}" if D[n]['kind'] == 'V' else f"{D[n]['target']:.0e}") for n in NAMES}
TLAB = {0.99: r'$\Vbar\geq0.99$', 0.97: r'$\Vbar\geq0.97$', 0.95: r'$\Vbar\geq0.95$', 1e4: r'$R_0=10^{4}$',
        5e4: r'$R_0=5\times10^{4}$', 1e5: r'$R_0=10^{5}$'}
RLAB = {1e4: '$10^{4}$', 5e4: r'$5\times10^{4}$', 1e5: '$10^{5}$'}
lines = []


def emit(s=''):
    lines.append(s)
    print(s)


def nq(x):
    return f'{x:,.0f}'.replace(',', '\\,')


def sig3(x):
    return f'{x:.3g}' if x >= 10 else f'{x:.2f}'


def hn(n):
    return f"$n={H[partner(n)]['n']}$"


# ── Table 1 ──────────────────────────────────────────────────────────────────────────────────────────────────────────
emit('% ---- Table 1: header, rows (hand | design per target) ----')
emit(' & ' + ' & '.join(f"\\multicolumn{{2}}{{c}}{{{TLAB[D[n]['target']]}}}" for n in NAMES) + r' \\')
emit(''.join(f'\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}' for i in range(len(NAMES))))
emit(' & ' + ' & '.join(f'{hn(n)} & {n}' for n in NAMES) + r' \\')
emit(r'\midrule')
FOM = (('loaded $Q$', 'Q', nq), (r'$\kappa/2\pi$ (GHz)', 'kappa_GHz', lambda x: f'{x:.1f}'),
       (r'$\beta$', 'beta', lambda x: f'{x:.3f}'), (r'$g_0/2\pi$ (GHz)', 'g_GHz', lambda x: f'{x:.3f}'),
       ('$C_{0}$', 'C_center', sig3), (r'$\langle C\rangle$', 'C_mean', lambda x: f'{x:.2f}'),
       (r'$\sigma_C/\langle C\rangle$', 'sigma_r', lambda x: f'{x:.2f}'), (r'$\langle\eta\rangle$', 'eta', lambda x: f'{x:.3f}'),
       (r'$\langle q\rangle$ (\%)', 'q', lambda x: f'{100 * x:.2f}'), (r'$\langle 1-s\rangle$ (\%)', 'dark', lambda x: f'{100 * x:.2f}'),
       (r'$\Vbar_{\max}$', 'V_max', lambda x: f'{x:.3f}'))
for lab, k, f in FOM:
    emit(lab + ' & ' + ' & '.join(f"{f(H[partner(n)]['fom'][k])} & {f(D[n]['fom'][k])}" for n in NAMES) + r' \\')
emit(r'\midrule')


def cell(dev, n, kind, t):
    """dev's value at target (kind, t), bold at the pair's own target"""
    if kind == 'V':
        r = dev['R_at'][str(t)]
        s = f"{r['R_k']:.1f}" if r['feasible'] else '0'
    else:
        v = dev['V_at'][f'{t:.0e}']
        s = f"{v['V']:.4f}" if v['feasible'] else '--'
    return f'\\textbf{{{s}}}' if (D[n]['kind'], D[n]['target']) == (kind, t) and s not in ('0', '--') else s


for kind, t, lab in (('V', 0.99, r'$R$ at $\Vbar\geq0.99$'), ('V', 0.97, r'$R$ at $\Vbar\geq0.97$'),
                     ('V', 0.95, r'$R$ at $\Vbar\geq0.95$'), ('R', 1e4, r'$\Vbar$ at $R=10^{4}$~s$^{-1}$'),
                     ('R', 5e4, r'$\Vbar$ at $R=5\times10^{4}$~s$^{-1}$'), ('R', 1e5, r'$\Vbar$ at $R=10^{5}$~s$^{-1}$')):
    emit(lab + ' & ' + ' & '.join(f'{cell(H[partner(n)], n, kind, t)} & {cell(D[n], n, kind, t)}' for n in NAMES) + r' \\')


def at_target(dev, n):
    return dev['R_at'][TKEY[n]] if D[n]['kind'] == 'V' else dev['V_at'][TKEY[n]]


emit(r'$\Tw$ at the target (ns) & ' + ' & '.join(
    f"{at_target(H[partner(n)], n)['T_w_ns']:.1f} & {at_target(D[n], n)['T_w_ns']:.1f}" for n in NAMES) + r' \\')
emit('kept & ' + ' & '.join(f"{at_target(H[partner(n)], n)['kept']:.2f} & {at_target(D[n], n)['kept']:.2f}"
                             for n in NAMES) + r' \\')


def fx(v, fmt='.4f'):
    """A value, or -- where the reduced model has no point (the hand-tuned n = 3 cut at 1e5 /s)."""
    return format(v, fmt) if v is not None and math.isfinite(v) else '--'


# ── Table S1 ─────────────────────────────────────────────────────────────────────────────────────────────────────────
emit('\n% ---- Table S1 (reduced model) rows (hand row above each design) ----')
for n in NAMES:
    for dev in (partner(n), n):
        hand = dev != n
        lab = hn(n) if hand else n
        b = F5[dev]
        vm = f"{b['V0']:.4f}/{b['V0_rule']:.4f}"
        if D[n]['kind'] == 'V':
            vt = D[n]['target']
            r = RULE[dev]
            row = r['rows'][str(vt)]
            cs = '--' if hand else f"{LAD[n]['gate']:.2f}"
            emit(f"{lab} & {vt} & {r['moments']['C_mean']:.2f} & {cs} & {r['scale_opt']['rule']['C_opt']:.2f} & "
                 f"{r['scale_opt']['exact']['C_opt']:.2f} & {vm} & {row['R_exact'] / 1e3:.1f}/{row['R_rule'] / 1e3:.1f}"
                 r' \\')
        else:
            f = FRS[dev]
            cs = '--' if hand else f"{LAD[n]['gate']:.2f}"
            emit(f"{lab} & {RLAB[D[n]['target']]} & {f['C_mean']:.2f} & {cs} & {f['C_opt_reduced']:.2f} & "
                 f"{f['C_opt']:.2f} & {vm} & {f['V']:.4f}/{fx(f['V_reduced'])}" r' \\')
    if n == 'C':
        emit(r'\midrule' + '\n' + r' & $R_0$ & $\langle C\rangle$ & $C^{*}$ & red. & full & $\Vbar_{\max}$ & $\Vbar$ \\'
             + '\n' + r'\midrule')

# ── the C* ladder ────────────────────────────────────────────────────────────────────────────────────────────────────
emit('\n% ---- C* ladder rows (not a table of the paper) ----')
for n in NAMES:
    r = LAD[n]
    emit(f"{n} & {r['x']:.2f} & {r['k']:.2f} & {r['small']:.2f} & {r['gate']:.2f} & {r['weight']:.2f} & "
         f"{r['window']:.2f} & {r['reduced']:.2f} & {r['design']:.2f}" r' \\')

# ── Table S2 ─────────────────────────────────────────────────────────────────────────────────────────────────────────
emit('\n% ---- Table S2 (Barrett-Kok) rows (hand row above each design) ----')
for n in NAMES:
    tk = f"{D[n]['kind']}{D[n]['target']:g}"
    for dev in (partner(n), n):
        r = BK[dev]
        t = r['targets'][tk]
        tgt = (f"{t['half_1pV']:.4f} & {t['F_at_kept']:.4f} & {t['F_at_kept_noleak']:.4f}" if 'F_at_kept' in t
               else '-- & -- & --')
        emit(f"{hn(n) if dev != n else n} & {tgt} & {r['full']['half_1pV']:.4f} & {r['full']['F']:.4f} & "
             f"{r['full']['F_noleak']:.4f}" r' \\')

# ── the cut family ───────────────────────────────────────────────────────────────────────────────────────────────────
emit('\n% ---- cut family rows (not a table of the paper) ----')
for n_, m in sorted(PAIRS['family'].items(), key=lambda kv: int(kv[0])):
    emit(f"{m['n']} & {m['kappa_GHz']:.1f} & {nq(m['Q'])} & {m['beta']:.3f} & {m['C_mean']:.2f} & {m['V_max']:.4f} & "
         f"{m['reached']} & {', '.join(m['starts']) or '--'}" r' \\')
g0 = [m['g_GHz'] for m in PAIRS['family'].values()]
emit(f"% g0/2pi of the family: {min(g0):.3f}-{max(g0):.3f} GHz")

# ── Table S3 ─────────────────────────────────────────────────────────────────────────────────────────────────────────
emit('\n% ---- Table S3 (1-degree tilt) rows ----')
for n in NAMES:
    r = POL['misalign_1deg'][n]
    emit(f"{n} & {r['ell'] * 1e4:.2f} & {r['ell_range'][0] * 1e4:.2f}--{r['ell_range'][1] * 1e4:.2f} & "
         f"{-r['dF'] * 1e4:.1f} & {r['d_one_minus_s'] * 1e7:.1f}" r' \\')

# ── numbers quoted in the text ───────────────────────────────────────────────────────────────────────────────────────
emit('\n% ---- text numbers ----')
for n in NAMES:
    h, d = at_target(H[partner(n)], n), at_target(D[n], n)
    if D[n]['kind'] == 'V':
        emit(f"% {n} vs {hn(n)}: R {d['R_k']:.2f}k vs {h['R_k']:.2f}k (+{100 * (d['R_k'] / h['R_k'] - 1):.1f} %)")
    else:
        emit(f"% {n} vs {hn(n)}: Vbar {d['V']:.5f} vs {h['V']:.5f}; 1 - Vbar {1 - d['V']:.3e} vs {1 - h['V']:.3e} "
             f"({100 * (1 - (1 - d['V']) / (1 - h['V'])):.1f} % lower)")
for n in NAMES:
    c = PAIRS['decomp'][n]
    if D[n]['kind'] == 'V':
        emit(f"% decomposition {n}: beta x{c['beta'] / c['hand']:.3f}, <C> x{c['C'] / c['beta']:.3f}, shape "
             f"x{c['design'] / c['C']:.3f} (total x{c['design'] / c['hand']:.3f})")
    else:
        emit(f"% decomposition {n}: 1-V {1 - c['hand']:.3e} -> beta {1 - c['beta']:.3e} -> <C> {1 - c['C']:.3e} -> design "
             f"{1 - c['design']:.3e}")
lo = lambda k, ns=NAMES: min(D[n]['fom'][k] for n in ns)
hi = lambda k, ns=NAMES: max(D[n]['fom'][k] for n in ns)
emit(f"% A-C: Q {lo('Q', 'ABC'):.0f}-{hi('Q', 'ABC'):.0f}, beta {lo('beta', 'ABC'):.4f}-{hi('beta', 'ABC'):.4f}; "
     f"all: beta {lo('beta'):.4f}-{hi('beta'):.4f}, 4g/kappa max {hi('fourg_over_kappa'):.3f}, "
     f"sigma_r {lo('sigma_r'):.3f}-{hi('sigma_r'):.3f}")
emit(f"% starts: sigma_r " + ', '.join(f"{k} {H[k]['fom']['sigma_r']:.3f}" for k in H) + '; beta '
     + ', '.join(f"{k} {H[k]['fom']['beta']:.4f}" for k in H))
a = D['A']['fom']
emit(f"% A trap {a['trap_uK']:.0f} uK, sigma {a['trap_sigma_nm']}; timing before gate {100 * HS['timing']['before']:.1f} %")
for n in NAMES:
    r = RULE.get(n) or FRS[n]
    emit(f"% rule {n}: <C> {D[n]['fom']['C_mean']:.3f}  reduced opt {LAD[n]['reduced']:.3f} "
         f"({100 * (LAD[n]['reduced'] / LAD[n]['design'] - 1):+.1f} %)  full opt {LAD[n]['full']:.3f} "
         f"({100 * (LAD[n]['full'] / LAD[n]['design'] - 1):+.1f} %)")
fl = [BK[n]['full']['F'] - BK[n]['full']['half_1pV'] for n in BK]
emit(f"% BK 30 ns: |F - (1+V)/2| max {max(map(abs, fl)):.2e} over {len(fl)} devices; ell removal raises F by "
     f"{min(BK[n]['full']['F_noleak'] - BK[n]['full']['F'] for n in BK):.2e}-"
     f"{max(BK[n]['full']['F_noleak'] - BK[n]['full']['F'] for n in BK):.2e}")
tg = [(n, BK[n]['targets'][f"{D[n]['kind']}{D[n]['target']:g}"]) for n in NAMES]
emit(f"% BK at the designs' targets: (1+V)/2 - F {min(t['half_1pV'] - t['F_at_kept'] for _, t in tg):.2e}-"
     f"{max(t['half_1pV'] - t['F_at_kept'] for _, t in tg):.2e}; false heralds "
     f"{min(t['F_at_kept_noleak'] - t['F_at_kept'] for _, t in tg):.2e}-{max(t['F_at_kept_noleak'] - t['F_at_kept'] for _, t in tg):.2e}")
if FAB:
    LC = 299792.458                                  # c in nm THz: the resonance wavelength is LC / f
    for n in NAMES:
        c = FAB.get(n, {})
        if all(b in c for b in ('-2', '0', '2')):
            if D[n]['kind'] == 'V':
                v = [c[b]['R_at'][TKEY[n]]['R_k'] for b in ('-2', '0', '2')]
                emit(f"% etch {n}: R " + '/'.join(f'{x:.2f}' for x in v) + f"  max change {100 * max(abs(x / v[1] - 1) for x in v):.1f} %"
                     f"  resonance shift " + '/'.join(f"{LC / c[b]['f_res_THz'] - LC / c['0']['f_res_THz']:+.2f}" for b in ('-2', '2')) + ' nm')
            else:
                v = [c[b]['V_at'][TKEY[n]]['V'] for b in ('-2', '0', '2')]
                emit(f"% etch {n}: V " + '/'.join(f'{x:.5f}' for x in v) + f"  max change {max(abs(x - v[1]) for x in v):.4f}"
                     f"  resonance shift " + '/'.join(f"{LC / c[b]['f_res_THz'] - LC / c['0']['f_res_THz']:+.2f}" for b in ('-2', '2')) + ' nm')
(HERE / 'out' / 'tables.tex').write_text('\n'.join(lines) + '\n')
