"""Figure style: figure widths in mm, the colours and markers of designs A-F (each drawn beside the hand-tuned cut it
started from, dashed in the design's colour), every axes in a full frame, Arial for text and math. The paper's figures
used the core-fonts Arial 2.82 (arial32.exe), which this repository does not distribute: put its TTF files in fonts/ to
reproduce them exactly; without them the figures use Liberation Sans (metric-compatible) or DejaVu Sans. Glyphs the
font lacks, e.g. the angle brackets, fall back to STIX sans."""
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib import _mathtext, font_manager

from registry import DES

MM = 1 / 25.4
HERE = Path(__file__).resolve().parent
OUT = HERE / 'out'
INK, MUTED, GRID = '#1a1a19', '#6b6a66', '#e4e3df'
COL = {n: v[3] for n, v in DES.items()}             # A-F, colour-blind checked (all pairs)
MK = {n: v[4] for n, v in DES.items()}
HAND_LS = (0, (3.2, 1.6))                           # the hand-tuned cut a design starts from: dashed, in its colour


def data():
    return json.loads((HERE / 'hs.json').read_text())


def _xheight(self, fontname, fontsize, dpi):
    """mathtext x-height from the 'x' glyph, as for fonts without a PCLT table: matplotlib 3.10 reads Arial's PCLT
    xHeight in the wrong units, which lifts superscripts 2.7x too high and spreads them."""
    return self.get_metrics(fontname, mpl.rcParams['mathtext.default'], 'x', fontsize, dpi).iceberg


def setup():
    _mathtext.TruetypeFonts.get_xheight = _xheight
    mpl.use('Agg')
    for f in sorted((HERE / 'fonts').glob('*.[Tt][Tt][Ff]')):
        font_manager.fontManager.addfont(str(f))
    have = {f.name for f in font_manager.fontManager.ttflist}
    sans = next(n for n in ('Arial', 'Liberation Sans', 'DejaVu Sans') if n in have)
    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
        'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
        'legend.fontsize': 6.5, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
        'lines.linewidth': 1.2, 'axes.edgecolor': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
        'text.color': INK, 'legend.frameon': False, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 600,
        'axes.spines.top': True, 'axes.spines.right': True, 'mathtext.fontset': 'custom', 'mathtext.rm': sans,
        'mathtext.it': f'{sans}:italic', 'mathtext.bf': f'{sans}:bold', 'mathtext.sf': sans,
        'mathtext.cal': sans, 'mathtext.fallback': 'stixsans'})
    OUT.mkdir(exist_ok=True)


def label(ax, s, x=-0.18, y=1.04):
    """Panel label in the Optica style: '(a)', regular weight, in the axes font."""
    ax.text(x, y, f'({s})', transform=ax.transAxes, fontsize=8, va='bottom', ha='left')


def save(fig, name):
    """Write <name>.pdf and a 200-dpi <name>.png to out/."""
    fig.savefig(OUT / f'{name}.pdf')
    fig.savefig(OUT / f'{name}.png', dpi=200)
    print('wrote', OUT / f'{name}.pdf')
