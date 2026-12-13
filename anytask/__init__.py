"""AnyTask: physics-first whole-body motion in 3D apparatus, complex terrain, and coupled multi-body worlds."""
from anyto import (
    ENV_MARGIN, G, INF, INT_NODES, KS_BETA, MOTOR_KNEE, NLP, RES_BOX, SA, SL, SV, TAU_MARGIN, VEL_MARGIN,
    add_hs_defects, align_quat_hemi, alloc_body_vars, audit_body_step, ballistic_flight_guess, cone,
    default_ipopt_opts, eval_hermite_interval, eval_quad, export_to_packet, fd_vel_acc, friction_cone_3d,
    friction_pyramid, huber_jerk, interp_q, jerk_sq, mirror_sym_cost, mujoco_penetration_scan,
    np_box_dist, np_capsule_dist, np_cylinder_dist, poly, pyramid_cone_viol, q_to_mj, quad, quat_err,
    quat_mul_xyzw, run_ipopt_nlp, ry_quat, ry_rz_quat, rz_ry_quat, sample_coupled_250hz,
    sample_multiphase_250hz, set_joints, solve_pose_ik,
    sx_box_dist, sx_capsule_dist, sx_cylinder_dist, sx_ks_min,
)
from anyto import Robot as _BaseRobot
from anyto.viz import (
    finalize_studio_scene, init_studio_scene as _init_studio_scene, render_studio_media,
    run_pipeline as run_extension_pipeline, save_filmstrip, save_poster_jpg, save_studio_mp4,
    xml_camera, xml_clone_robot_body, xml_geom, xml_lights, xml_materials, xml_merge_mjcf,
)
from .apparatus import (
    Box, Capsule, Cylinder, Plane, Scene,
    air_arc_guess, audit_single_body_250hz,
    interp_cols, jac_wrench, kin_fn, multi_cone_3d, run_standard_task,
    selfcol_ik_term, stance_guess, strip_idxs,
)
from .registry import DOMAINS, TASKS, default_out_dir, load_task_module, tasks_in_domain
from .robots import (
    FOOT_PTS, HAND_NAMES, ROOT, ApparatusRobot, config_path, inject_hand_spheres_xml,
)


def Robot(adapter, **kw) -> _BaseRobot:
    """Load an AnyTask native robot config into an anyto.Robot."""
    return _BaseRobot(config_path(adapter), asset_root=ROOT, **kw)


def init_studio_scene(robot_mjcf, out_xml, hand_spheres_robot: str | None = None, **kw):
    """AnyTask studio scene initializer wrapping anyto.viz.init_studio_scene with JSON-driven hand spheres."""
    user_hook = kw.pop('post_init_fn', None)

    def _hook(root, asset, wb):
        if hand_spheres_robot:
            inject_hand_spheres_xml(root, asset, wb, hand_spheres_robot)
        if user_hook is not None:
            user_hook(root, asset, wb)

    return _init_studio_scene(robot_mjcf, out_xml, post_init_fn=_hook, **kw)
