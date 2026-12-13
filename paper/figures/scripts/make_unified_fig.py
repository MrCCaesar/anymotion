"""Publication figure for the Unified Declarative Multi-Body TO Compiler (anyto.unified).

Generates paper/figures/unified_compiler.pdf (pure vector, CPU only, no outputs/ dependency).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
FIG = HERE.parent

INK = '#222222'
MUTED = '#5a6270'
BLUE = '#0072B2'
BLUE_BG = '#eef4fb'
GREEN = '#009E73'
GREEN_BG = '#eefaf4'
ORANGE = '#D55E00'
ORANGE_BG = '#fff5eb'
PURPLE = '#882255'
PURPLE_BG = '#f7eff5'
SLATE = '#3b4252'
SLATE_BG = '#f2f4f7'


def setup():
    matplotlib.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['DejaVu Serif'],
        'font.size': 6.5,
        'pdf.fonttype': 42,
        'mathtext.fontset': 'dejavuserif',
    })


def card(ax, x, y, w, h, title, lines, fc, ec, *, hdr_h=0.38, title_fs=5.3, body_fs=4.4, dy=0.33, y_pad=0.22, align='left'):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle='round,pad=0.0,rounding_size=0.08',
        fc=fc, ec=ec, lw=0.85, zorder=2,
    ))
    ax.add_patch(FancyBboxPatch(
        (x, y + h - hdr_h), w, hdr_h,
        boxstyle='round,pad=0.0,rounding_size=0.08',
        fc=ec, ec=ec, lw=0.85, zorder=3,
    ))
    ax.add_patch(plt.Rectangle((x, y + h - hdr_h), w, hdr_h * 0.35, fc=ec, ec='none', zorder=3))
    ax.text(x + w / 2, y + h - hdr_h / 2, title, ha='center', va='center',
            color='white', fontsize=title_fs, weight='bold', zorder=4)
    y0 = y + h - hdr_h - y_pad
    for i, ln in enumerate(lines):
        if isinstance(ln, tuple):
            txt, weight, color = ln
        else:
            txt, weight, color = ln, 'normal', INK
        tx = x + w / 2 if align == 'center' else x + 0.13
        ax.text(tx, y0 - i * dy, txt, ha=align, va='center',
                fontsize=body_fs, weight=weight, color=color, zorder=4)


def arrow(ax, x0, y0, x1, y1, c=INK, lw=0.95, rad=0.0):
    ax.annotate(
        '', xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle='-|>', lw=lw, color=c, mutation_scale=8.5,
            connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0,
        ),
        zorder=5,
    )


def make_figure(out: Path):
    setup()
    fig, ax = plt.subplots(figsize=(7.16, 2.95))
    ax.set_xlim(0, 15.6)
    ax.set_ylim(0, 6.20)
    ax.axis('off')

    # ---- Column 1: 504 Tasks from two layers ----
    x1, w1 = 0.08, 2.92
    card(
        ax, x1, 3.28, w1, 2.80,
        'AnyFlip (489 tasks)',
        [
            ('3-word stunt grammar', 'bold', BLUE),
            '8 robots (6–29 DoF)',
            'feet, soles, wheel patches',
            '236/489 mirror-symmetric',
            ('problem_to_motion_spec()', 'normal', MUTED),
            'RefTrack + pure-axis spin',
        ],
        BLUE_BG, BLUE, dy=0.36, y_pad=0.26,
    )
    card(
        ax, x1, 0.22, w1, 2.80,
        'AnyTask (15 tasks)',
        [
            ('3D parkour & apparatus', 'bold', ORANGE),
            'Multi-body up to 58 DoF',
            'Passive 6-DoF props ($n_j{=}0$)',
            'Bars, tethers, coupling',
            ('build_motion_spec()', 'normal', MUTED),
            'vault: 3 stage NLPs',
        ],
        ORANGE_BG, ORANGE, dy=0.36, y_pad=0.26,
    )

    # ---- Column 2: Single Declarative IR + Universal Cost ----
    x2, w2 = 3.44, 4.30
    card(
        ax, x2, 1.38, w2, 4.70,
        'Single Declarative IR (MotionSpec)',
        [
            ('BodySpec:', 'bold', GREEN),
            '  robots, passive props ($n_j{=}0$), mirror flag',
            ('PhaseSpec & ContactSpec (5 kinds):', 'bold', GREEN),
            '  ee, surface (planes / curved / wrench),',
            '  bar_grip, tether (tension), coupled ($\\pm f$)',
            ('ClearanceSpec:', 'bold', GREEN),
            '  conservative SDFs, self & inter-body',
            ('Typed goals & phase toggles:', 'bold', GREEN),
            '  StateFix, OrientFix, BoxGoal, JointBox,',
            '  QuatCone, RefTrack, Frame/BodyVel,',
            '  $C^1$ PeriodicGoal, monotone SpinGoal',
        ],
        GREEN_BG, GREEN, dy=0.355, y_pad=0.26,
    )
    card(
        ax, x2, 0.22, w2, 0.94,
        'Froude DimensionlessCostCfg()',
        [
            '$L_c{=}h_{\\mathrm{ref}},\\ T_c{=}\\sqrt{h_{\\mathrm{ref}}/g},\\ F_c{=}mg$  |  $n_{\\mathrm{custom}}{=}0$',
        ],
        '#ffffff', GREEN, hdr_h=0.38, body_fs=4.7, y_pad=0.28, align='center',
    )

    # ---- Column 3: Unified Compiler + Verification Badge ----
    x3, w3 = 8.18, 4.00
    card(
        ax, x3, 1.98, w3, 4.10,
        'compile_motion(spec)',
        [
            ('1. Auto impact & coupling graph', 'bold', PURPLE),
            '   airborne$\\to$contact: $M\\Delta v = J_c^\\top P_{\\mathrm{imp}}$',
            ('2. Exact mirror subspace (opt.)', 'bold', PURPLE),
            '   $(q,v,u,f)=(E_q q_r, E_v v_r, E_u u_r, E_f f_r)$',
            '   1.8\u20132.0\u00d7 fewer vars (236/489 tasks)',
            ('3. $\\mathbb{R}^3\\times\\mathrm{SO}(3)$ Hermite-Simpson', 'bold', PURPLE),
            '   4th-order Magnus; 3 knots + 4 interior',
            '   + 2 Gauss ring nodes; wheel wrench',
            ('4. Parametric AD & auto C-JIT v5', 'bold', PURPLE),
            '   Merged Simpson + NLP.params cache',
        ],
        PURPLE_BG, PURPLE, dy=0.335, y_pad=0.24,
    )
    card(
        ax, x3, 0.22, w3, 1.54,
        'Compiles 504 / 504 Tasks',
        [
            ('One shared DimensionlessCostCfg()', 'bold', INK),
            'No untyped constraints ($n_{\\mathrm{custom}}=0$)',
            ('tests/test_unified_to.py', 'normal', MUTED),
        ],
        '#ffffff', PURPLE, hdr_h=0.38, body_fs=4.75, dy=0.34, y_pad=0.24, align='center',
    )

    # ---- Column 4: Solve, Audit & Closed-Loop ----
    x4, w4 = 12.62, 2.90
    card(
        ax, x4, 3.38, w4, 2.70,
        'Solve & 250 Hz Audit',
        [
            ('Adaptive IPOPT / MUMPS', 'bold', SLATE),
            'Cold-start + adaptive INT',
            'Batched C-JIT RNEA audit',
            'Base resid., PMSM, $\\tau/\\tau_{\\max}$',
            'MuJoCo penetration check',
            ('receipt.json + .npz', 'normal', MUTED),
        ],
        SLATE_BG, SLATE, dy=0.35, y_pad=0.24,
    )
    card(
        ax, x4, 0.22, w4, 2.90,
        'Stage 2: BlinkMimic 2',
        [
            ('SuperMimic WM + BPTT', 'bold', SLATE),
            ('AnyFlip:', 'bold', BLUE),
            '  flight proj. + wheel embed.',
            ('AnyTask:', 'bold', ORANGE),
            '  3D arenas, mjEQ_CONNECT',
            'Delay / mass / PD DR',
            ('FP32 ONNX + CPU audit', 'normal', MUTED),
        ],
        '#ffffff', SLATE, dy=0.33, y_pad=0.24,
    )

    # ---- Connecting Arrows ----
    arrow(ax, x1 + w1 + 0.05, 4.68, x2 - 0.05, 4.40, c=BLUE)
    arrow(ax, x1 + w1 + 0.05, 1.62, x2 - 0.05, 2.35, c=ORANGE)
    arrow(ax, x2 + w2 + 0.05, 3.73, x3 - 0.05, 4.05, c=GREEN)
    arrow(ax, x2 + w2 + 0.05, 0.69, x3 - 0.05, 2.55, c=GREEN, rad=0.14)
    arrow(ax, x3 + w3 + 0.05, 4.55, x4 - 0.05, 4.68, c=PURPLE)
    arrow(ax, x4 + w4 / 2, 3.34, x4 + w4 / 2, 3.16, c=SLATE)

    fig.savefig(out, bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)
    print(f'wrote {out}')


if __name__ == '__main__':
    make_figure(FIG / 'unified_compiler.pdf')
