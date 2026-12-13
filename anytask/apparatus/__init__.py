"""AnyTask apparatus primitives, coupling laws, and shared task builder."""
from .builder import (
    air_arc_guess, audit_single_body_250hz, clr, compile_build, contact_arrays, edge_times,
    from_bodies_sol, from_unified_sol,
    multi_cone_3d, run_single_body_task, run_standard_task,
    solve_unified, stance_guess, standard_studio_lights, to_bodies_guess, to_unified_guess,
)
from .coupling import (
    interp_cols, jac_wrench, kin_fn, selfcol_ik_term, strip_idxs,
)
from .primitives import Box, Capsule, Cylinder, Plane, Scene

__all__ = [
    'Box', 'Capsule', 'Cylinder', 'Plane', 'Scene',
    'air_arc_guess', 'audit_single_body_250hz', 'clr', 'compile_build', 'contact_arrays',
    'edge_times', 'from_bodies_sol', 'from_unified_sol',
    'multi_cone_3d', 'run_single_body_task', 'run_standard_task',
    'solve_unified', 'stance_guess', 'standard_studio_lights', 'to_bodies_guess', 'to_unified_guess',
    'interp_cols', 'jac_wrench', 'kin_fn',
    'selfcol_ik_term', 'strip_idxs',
]
