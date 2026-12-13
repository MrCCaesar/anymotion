"""Pillar 1 (AnyTO) portal data builder: solver formulation, measured benchmarks, scaling, and C-JIT policy."""
from __future__ import annotations
import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GH = 'https://github.com/fan-ziqi/anymotion'

_ACRONYMS = {
    'so3': 'SO(3)', 'su2': 'SU(2)', 'ks': 'KS', 'sdf': 'SDF', 'pmsm': 'PMSM',
    'mj': 'MuJoCo', 'fd': 'FD', 'ngon': 'n-gon', '32bit': '32-bit', '4quadrant': '4-Quadrant',
    'quat': 'Quaternion', 'exp3': 'exp3', 'int': 'INT', 'yaw': 'Yaw', 'mat': 'Matrix',
    'web': 'Web', 'vs': 'vs.', 'order4': 'Order-4',
}


def _pretty_proof_name(slug: str) -> str:
    parts = [_ACRONYMS.get(tok, tok.capitalize()) for tok in slug.split('_') if tok]
    return ' '.join(parts)


def collect_proofs(inv_path: Path | None = None) -> list[dict]:
    """Parse all formal SymPy proofs (I01..I28) and property invariants (I29..I34) from tests/test_invariants.py."""
    path = inv_path or (ROOT / 'tests/test_invariants.py')
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    proofs: list[tuple[int, dict]] = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        is_sympy = node.name == 'FormalSymbolicProofs'
        for fn in node.body:
            if not isinstance(fn, ast.FunctionDef):
                continue
            m = re.match(r'^test_i(\d+)_(.+)$', fn.name)
            if not m:
                continue
            num = int(m.group(1))
            doc = (ast.get_docstring(fn) or '').splitlines()[0].strip()
            detail = re.sub(r'^I\d+\s+(?:Theorem|Property)\s*:\s*', '', doc)
            proofs.append((num, dict(
                id=f'I{num:02d}',
                name=_pretty_proof_name(m.group(2)),
                kind='sympy' if is_sympy else 'property',
                status='Proved (SymPy)' if is_sympy else 'Verified (Property)',
                detail=detail,
            )))
    proofs.sort(key=lambda item: item[0])
    return [p for _, p in proofs]


# Core formulation pillars rendered as the AnyTO "how it works" strip.
FORMULATION = [
    dict(k='Compiler', v='anyto.unified', d='Single declarative MotionSpec compiler covering all 504 AnyFlip & AnyTask motions with zero custom constraints and parametric v5 auto-JIT (NLP.params).'),
    dict(k='Objective', v='Dimensionless', d='One calibrated Froude DimensionlessCostCfg normalized by mass, gravity, height, and motor limits — zero per-task weight tuning.'),
    dict(k='Symmetry', v='1.77–1.97× Mirror', d='Exact algebraic sagittal mirror subspace (q = Eq·qr, v = Ev·vr, u = Eu·ur, f = Ef·fr) with automatic contact & clearance deduplication.'),
    dict(k='Refinement & Audit', v='Stage-1.5 · 250 Hz', d='4th-order SO(3) Magnus Hermite-Simpson dynamics, adaptive 4-pt interior envelopes, Stage-1.5 mj_geomDistance witness-point refinement (anyto/refine.py), and 250 Hz audits (anyto/audit.py).'),
]

UNIFIED_COMPILER = dict(
    summary='One declarative multi-body compiler (anyto.unified) lowers every MotionSpec into a parametric block-sparse CasADi NLP using one identical DimensionlessCostCfg() and zero custom escape-hatch constraints (0 / 504 tasks across 8 morphologies and 15 3D arenas up to 58-DoF dual-humanoid trapeze).',
    flow=[
        dict(step='01 · Declare', title='MotionSpec', detail='Bodies, contact graph, clearances (incl. at="all"), pure-axis SpinGoal, RefTrackGoal, and shared DimensionlessCostCfg()'),
        dict(step='02 · Lower', title='Symbolic Dynamics', detail='MJCF Featherstone RNEA, 10-param CRBA, O(N) joint momentum, local-FK self-collision + 1.77–1.97× mirror subspace'),
        dict(step='03 · Solve', title='Adaptive v5 NLP', detail='4th-order Magnus Hermite-Simpson, adaptive 4-pt interior envelopes, parametric NLP.params + v5 auto-JIT, auto impact impulses'),
        dict(step='04 · Refine & Audit', title='Stage-1.5 & 250 Hz', detail='Stage-1.5 mj_geomDistance witness-point refinement (anyto/refine.py) + geometry, visual, contact & provenance audits (anyto/audit.py)'),
    ],
    primitives=[
        dict(kind='Bodies', spec='BodySpec', semantics='Floating-base R³ × SO(3) articulated trees & passive 6-DoF props from MJCF, per-body scaling, optional inactive phases', coverage='1 to 2+ bodies (up to 58-DoF dual-G1 trapeze)'),
        dict(kind='Contacts & Coupling', spec='ContactSpec (ee · surface · bar_grip · tether · coupled)', semantics="Flat-ground EE (point/sole/wheel & rounded-hand patch moment), 3D planes & manifolds, cylindrical bar cones, unilateral tension cables, bilateral Newton's 3rd-law (-f / +f), and automatic impact impulses", coverage='All 504 tasks (8 morphologies + 15 arenas)'),
        dict(kind='Clearances', spec="ClearanceSpec (nodes · mid · both · interior · all)", semantics='Conservative KS soft-min obstacle SDF, floor clearance, local-FK self-collision, and inter-body separation across knots, midpoints, and 4-point interior nodes', coverage='Parkour walls, poles, bars, overhangs, multi-body'),
        dict(kind='Goals & Topology', spec='StateFix · BoxGoal · QuatCone · OrientFix · RotEntry · JointBox · PostureHint · RefTrackGoal · FrameGoal · FrameDiffGoal · MidpointGoal · BodyVelGoal · SpinGoal · PeriodicGoal', semantics='Boundary fixes, sign-invariant SO(3) targets, selective-axis reference tracking, monotone pure-axis spin integral W, and exact C¹ spatial-shift periodicity', coverage='360°–1080° flips, 4.95-rev dive, periodic ladder & flair'),
        dict(kind='Universal Cost', spec='DimensionlessCostCfg', semantics='Zero-tuning Froude dimensionless stage & smoothness cost (effort, phase-interpolated posture prior, aerial tuck bell, O(N) anti-swimming Lj, hub damping, Huber jerk, impulse)', coverage='Identical default instance on 504 / 504 tasks'),
        dict(kind='Mirror Subspace', spec='mirror_subspace = True', semantics='Exact sagittal projection q = Eq·qr, v = Ev·vr, u = Eu·ur, f = Ef·fr with automatic mirrored force & clearance deduplication', coverage='1.77–1.97× NLP reduction on symmetric stunts'),
        dict(kind='Stage-1.5 & Audits', spec='refine_trajectory_mj · tree_collision_pairs · audit_visual_clearance · audit_contact_quality · asset_fingerprints', semantics='Stage-1.5 mj_geomDistance witness-point manifold refinement (anyto/refine.py) plus generic geometry, visual-mesh, stance hover/slip, and recursive SHA-256/MD5 asset-provenance audits (anyto/audit.py)', coverage='Generic across all MJCF morphologies & 3D arenas'),
    ],
    totalTasks=504,
    anyflipTasks=489,
    anytaskTasks=15,
    customConstraints=0,
)

# Parametric v5 C-JIT policy metadata (populated live from outputs/anyto/bench/cjit_ablation.json).
SOLVER_POLICY = dict(
    jitDefault=1, cacheVer='v5',
    note='Separating runtime numeric constants into NLP.params enables cross-task archetype reuse, so both NLP-block C-JIT (blk_*.so, -march=native, 8k–2.2M ops) and batched audit kernels (bf_*.so) default to on (ANYTO_JIT=1, cache v5). Set ANYTO_JIT=0 to opt out cleanly to CasADi SX VM.',
)


_load = lambda p: json.loads(p.read_text()) if p.is_file() else None


def bench_inputs(bench_path: Path | None = None, flip_bench: Path | None = None) -> list[Path]:
    """Files that feed collect_anyto (used by the build fingerprint)."""
    bp = bench_path or (ROOT / 'outputs/anyto/bench/anyto_bench.json'); fb = flip_bench or (ROOT / 'outputs/anyflip/benchmarks')
    return [bp, *(bp.parent / n for n in ('robot_scaling.json', 'dof_scaling.json', 'solver_ablation.json', 'cjit_ablation.json')),
            fb / 'bench_to.json', ROOT / 'outputs/baselines/pinocchio/results.json',
            ROOT / 'anyto/unified/spec.py', ROOT / 'anyto/unified/compiler.py', ROOT / 'anyto/refine.py', ROOT / 'anyto/audit.py',
            ROOT / 'tests/test_invariants.py', ROOT / 'anyto/BENCHMARK.md']


def collect_anyto(bench_path: Path | None = None, flip_bench: Path | None = None) -> dict:
    bp = bench_path or (ROOT / 'outputs/anyto/bench/anyto_bench.json'); bdir = bp.parent
    fb = flip_bench or (ROOT / 'outputs/anyflip/benchmarks')
    bench = _load(bp) or {}
    rs = (_load(bdir / 'robot_scaling.json') or {}).get('robots', [])
    scaling = [dict(robot=r['robot'], nj=r.get('nj'), nv=r.get('nv'), mass=r.get('mass_kg'), load=r.get('load_cold_ms'),
                    **{f'{k}Ms': r[k].get('jit_ms') for k in ('fk', 'rnea', 'crba') if isinstance(r.get(k), dict)},
                    **{f'{k}X': r[k].get('speedup_vs_scalar') for k in ('fk', 'rnea', 'crba') if isinstance(r.get(k), dict)}) for r in rs]
    pin_raw = _load(ROOT / 'outputs/baselines/pinocchio/results.json') or {}
    pinocchio = []
    for nm, v in (pin_raw.get('robots') or {}).items():
        u, sa, sp = v['us_per_call'], v['symbolic']['anyto'], v['symbolic']['pinocchio_sx']
        acc = v['accuracy']['pinocchio_vs_anyto']
        psx = u.get('pinocchio_sx_raw_c') or u.get('pinocchio_sx_c') or {}
        pin_hk = sp.get('raw_hess_n_instructions', sp['hess_n_instructions'])
        pinocchio.append(dict(
            robot=nm, dof=v['act_dof'], maxRelErr=max(acc['rnea']['max_rel'], acc['crba']['max_rel']),
            anytoRneaUs=u['anyto_c']['rnea'], pinSxRneaUs=psx.get('rnea'), pinRneaUs=u['pinocchio_cpp']['rnea'],
            anytoCrbaUs=u['anyto_c']['crba'], pinSxCrbaUs=psx.get('crba'), pinCrbaUs=u['pinocchio_cpp']['crba'],
            anytoJacUs=u['anyto_c']['rnea_jac'], pinSxJacUs=psx.get('rnea_jac'), pinAnaUs=u['pinocchio_cpp']['rnea_derivatives'],
            anytoHessK=round(sa['hess_n_instructions'] / 1e3), pinHessK=round(pin_hk / 1e3),
            anytoHessUs=u['anyto_c']['rnea_hess'], pinHessUs=psx.get('rnea_hess'),
        ))
    cj = _load(bdir / 'cjit_ablation.json') or {}
    policy = dict(
        SOLVER_POLICY,
        cacheVer=cj.get('cache_ver', SOLVER_POLICY['cacheVer']),
        hopper=cj.get('hopper'),
        coupled=cj.get('coupled_toss'),
    )
    dof = (_load(bdir / 'dof_scaling.json') or {}).get('dof_scaling_250hz') or bench.get('dof_scaling_250hz') or []
    solvers = [s for s in (_load(bdir / 'solver_ablation.json') or {}).get('solvers', []) if s.get('available')]
    to = _load(fb / 'bench_to.json') or {}
    to_env = (to.get('env') or to.get('environment') or {}) if to else {}
    batch = dict(tasks=to.get('total_tasks'), converged=to.get('total_converged'), wallS=to.get('to_wall_s'), totalS=to.get('total_wall_s'),
                 cpuS=to.get('total_cpu_solve_s'), workers=to.get('workers'), cores=to_env.get('physical_cores'),
                 cacheMiB=to.get('cache_mib'), cacheFiles=to.get('cache_files'), jitDefault=policy['jitDefault'],
                 peakRamMiB=to.get('peak_sys_used_mib'), cpu=to_env.get('cpu')) if to else {}
    proofs = collect_proofs()
    n_sympy = sum(1 for p in proofs if p['kind'] == 'sympy')
    proof_summary = dict(sympy=n_sympy, property=len(proofs) - n_sympy, total=len(proofs),
                         range=f"{proofs[0]['id']}–{proofs[-1]['id']}" if proofs else '')
    return dict(
        tagline='Pure-Python/CasADi R3 x SO(3) unified declarative multi-body trajectory optimization compiler.',
        bench=bench, scaling=scaling, pinocchio=pinocchio, dof=dof, solvers=solvers, batch=batch, policy=policy,
        formulation=FORMULATION, unified=UNIFIED_COMPILER, proofs=proofs, proofSummary=proof_summary,
        codeUrl=f'{GH}/tree/main/anyto',
        unifiedUrl=f'{GH}/tree/main/anyto/unified',
        benchUrl=f'{GH}/blob/main/anyto/BENCHMARK.md',
    )
