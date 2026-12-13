"""Unitree G1 task-level pose presets (kept out of generic anytask.robots.ApparatusRobot)."""
import numpy as np
from anyto import set_joints
from anytask.robots import ApparatusRobot


class G1TaskRobot(ApparatusRobot):
    """Thin task helper adding G1 bipedal stand/crouch/tuck seed poses."""

    def g1_stand_pose(self, x: float, z_floor: float = 0.0, yaw: float = 0.0,
                      hip: float = -0.22, sh_p: float = -0.25, sh_r: float = 0.18, elb: float = 0.60) -> np.ndarray:
        return self.make_pose([x, 0.0, z_floor], 0.78, yaw, 0.0, [
            ('hip_pitch_joint', hip, False), ('knee_joint', -2.0 * hip, False), ('ankle_pitch_joint', hip, False),
            ('shoulder_pitch_joint', sh_p, False), ('shoulder_roll_joint', sh_r, True), ('elbow_joint', elb, False)])

    def g1_crouch_pose(self, x: float, z_floor: float = 0.0, yaw: float = 0.0, pitch: float = 0.18,
                       sh_p: float = -0.55, sh_r: float = 0.25) -> np.ndarray:
        return self.make_pose([x, 0.0, z_floor], 0.58, yaw, pitch, [
            ('hip_pitch_joint', -1.08, False), ('knee_joint', 1.65, False), ('ankle_pitch_joint', -0.72, False),
            ('shoulder_pitch_joint', sh_p, False), ('shoulder_roll_joint', sh_r, True), ('elbow_joint', 0.85, False)])

    def g1_tuck_joints(self, hip: float = -1.95, knee: float = 2.25, sh_p: float = -0.85,
                       sh_r: float = 0.20, elb: float = 1.35, waist_p: float = 0.0) -> np.ndarray:
        q = self.tree.neutral()
        set_joints(self, q, [('hip_pitch_joint', hip, False), ('knee_joint', knee, False), ('ankle_pitch_joint', 0.35, False),
                             ('shoulder_pitch_joint', sh_p, False), ('shoulder_roll_joint', sh_r, True), ('elbow_joint', elb, False)], sym=True, clip_margin=0.05)
        if waist_p: set_joints(self, q, [('waist_pitch_joint', waist_p)], clip_margin=0.05)
        return q[self.iq].copy()
