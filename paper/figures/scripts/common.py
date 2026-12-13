"""Shared helpers for AnyFlip paper figures: palette, 8 robot adapters, MuJoCo still rendering."""
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault('MUJOCO_GL', 'egl')
ROOT = Path(__file__).resolve().parents[3]
ROBOTS = ('l2w', 'l2', 'as2w', 'as2', 'beni', 'tron2_wf', 'tron2_sf', 'g1')
ROBOT_LABEL = {
    'l2w': 'L2-W',
    'l2': 'L2',
    'as2w': 'As2-W',
    'as2': 'As2',
    'beni': 'Beni',
    'tron2_wf': 'TRON 2-WF',
    'tron2_sf': 'TRON 2-SF',
    'g1': 'G1',
}

# colorblind-safe Okabe-Ito-harmonized palette across all figures
C = dict(
    l2w='#0072B2',
    l2='#56B4E9',
    as2w='#D55E00',
    as2='#E69F00',
    beni='#882255',
    tron2_wf='#CC79A7',
    tron2_sf='#332288',
    g1='#009E73',
    ink='#222222',
    grey='#8a8f98',
    light='#d9dde3',
    push='#cfe3f5',
    flight='#fbe3c2',
    land='#d5ecd9',
    takeoff='#E69F00',
    touchdown='#CC79A7',
    ref='#56B4E9',
    v0='#0072B2',
    v3='#D55E00',
)


def setup_mpl():
    import matplotlib as mpl
    mpl.rcParams.update({
        'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'font.size': 7, 'axes.labelsize': 7,
        'axes.titlesize': 7, 'legend.fontsize': 6, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
        'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'lines.linewidth': 1.0,
        'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'savefig.dpi': 300,
        'mathtext.fontset': 'dejavuserif',
    })
    return mpl


def adapter_path(robot):
    for name in (f'anyflip/configs/{robot}.json', f'anyflip/configs/{robot}_to.json'):
        if (ROOT / name).exists():
            return ROOT / name
    raise FileNotFoundError(robot)


def adapter(robot):
    from anyflip import load_spec
    return load_spec(adapter_path(robot))


def load_packet(d, tid, dense=False):
    return dict(np.load(Path(d) / tid / ('dense.npz' if dense else 'packet.npz')))


class Scene:
    """MuJoCo model of one robot with a plain floor; renders kinematic poses (qpos set directly)."""

    def __init__(self, robot, width=640, height=480, tint=True):
        import mujoco
        self.mj = mujoco
        spec = adapter(robot)
        ms = mujoco.MjSpec.from_file(str(ROOT / spec['mjcf']))
        if not any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in ms.joints):
            ms.body(spec['base_link']).add_freejoint()
        ms.add_texture(name='grid', type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                       rgb1=[.93, .94, .96], rgb2=[.86, .88, .91], width=512, height=512)
        mat = ms.add_material(name='grid', texrepeat=[10, 10])
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'grid'
        ms.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[30, 30, .1], material='grid')
        ms.worldbody.add_light(pos=[1, -2, 6], dir=[-.2, .3, -1], diffuse=[.8, .8, .8], castshadow=False)
        ms.visual.headlight.ambient = [.5, .5, .5]
        ms.visual.headlight.diffuse = [.55, .55, .55]
        ms.add_texture(name='sky', type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
                       rgb1=[1, 1, 1], rgb2=[1, 1, 1], width=64, height=64)
        ms.visual.global_.offwidth, ms.visual.global_.offheight = max(width, 640), max(height, 480)
        self.m = ms.compile()
        self.d = mujoco.MjData(self.m)
        self.floor = int(np.where(self.m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)[0][0])
        self.r = mujoco.Renderer(self.m, height, width)
        self.qadr = None
        self.rgba0 = self.m.geom_rgba.copy()
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    def set_names(self, names):
        self.qadr = [self.m.jnt_qposadr[self.m.joint(str(n)).id] for n in names]

    def pose(self, root_pos, quat, joints, dx=(0, 0, 0)):
        self.d.qpos[:3] = np.asarray(root_pos) + np.asarray(dx)
        self.d.qpos[3:7] = quat
        self.d.qpos[self.qadr] = joints
        self.mj.mj_kinematics(self.m, self.d)

    def color(self, rgb, alpha=1.0):
        g = np.arange(self.m.ngeom) != self.floor
        if rgb is None:
            self.m.geom_rgba[:] = self.rgba0
        else:
            self.m.geom_rgba[g] = [*(np.asarray(rgb, float) / 255.0), alpha]
            self.m.geom_matid[g] = -1

    def camera(self, lookat, distance, azimuth, elevation=-8):
        self.cam.lookat[:] = lookat
        self.cam.distance, self.cam.azimuth, self.cam.elevation = distance, azimuth, elevation

    def render(self):
        self.r.update_scene(self.d, self.cam)
        return self.r.render().copy()

    def render_mask(self):
        self.r.enable_segmentation_rendering()
        self.r.update_scene(self.d, self.cam)
        seg = self.r.render()
        self.r.disable_segmentation_rendering()
        gid, typ = seg[..., 0], seg[..., 1]
        return (typ == self.mj.mjtObj.mjOBJ_GEOM) & (gid != self.floor)


def stance_pose(lib, robot, stance):
    """First packet frame of a task that starts in the given stance (used to render stances)."""
    key = {
        'l2w': {'Q': 'Q2Q_jump', 'H': 'H2H_jump', 'F': 'F2F_jump'},
        'l2': {'Q': 'Q2Q_jump', 'H': 'H2H_jump', 'F': 'F2F_jump'},
        'as2w': {'Q': 'Q2Q_jump', 'H': 'H2H_jump', 'F': 'F2F_jump'},
        'as2': {'Q': 'Q2Q_jump', 'H': 'H2H_jump', 'F': 'F2F_jump'},
        'beni': {'stand': 'stand_jump'},
        'tron2_wf': {'stand': 'stand_jump'},
        'tron2_sf': {'stand': 'stand_jump'},
        'g1': {'stand': 'stand_jump', 'all4': 'all4_jump', 'handstand': 'handstand_jump'},
    }[robot][stance]
    return load_packet(lib, key), key


def cam_basis(az_deg, el_deg):
    az, el = np.radians(az_deg), np.radians(el_deg)
    f = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    right = np.cross(f, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, f)
    return f, right, up


def project(scene, pts, width, height):
    f, right, up = cam_basis(scene.cam.azimuth, scene.cam.elevation)
    pos = np.asarray(scene.cam.lookat) - scene.cam.distance * f
    v = np.asarray(pts, float) - pos
    z = v @ f
    t = np.tan(np.radians(scene.m.vis.global_.fovy) / 2)
    y = (v @ up) / z / t * height / 2
    x = (v @ right) / z / t * height / 2
    return np.stack([width / 2 + x, height / 2 - y], -1)


def composite_exposures(scene, frames, width, height, bg=(255, 255, 255), band=14):
    img = np.full((height, width, 3), bg, np.uint8)
    gl = project(scene, [scene.cam.lookat[:2].tolist() + [0.0]], width, height)[0, 1]
    gy = int(round(gl))
    scene.ground_row = gy
    img[gy:gy + band, :] = (238, 240, 243)
    img[gy:gy + 2, :] = (175, 180, 188)
    for fr in frames:
        scene.color(fr.get('rgb'))
        scene.pose(*fr['pose'], dx=fr.get('dx', (0, 0, 0)))
        im = scene.render()
        mk = scene.render_mask()
        al = fr.get('alpha', 1.0)
        img[mk] = (al * im[mk] + (1 - al) * img[mk]).astype(np.uint8)
    return img


def crop(img, pad=8, bg=(255, 255, 255)):
    diff = (np.abs(img.astype(int) - np.array([[bg]])).sum(-1) > 12) & (np.abs(img.astype(int) - np.array([[(238, 240, 243)]])).sum(-1) > 12) & (np.abs(img.astype(int) - np.array([[(175, 180, 188)]])).sum(-1) > 12)
    ys, xs = np.where(diff)
    y0, y1, x0, x1 = max(ys.min() - pad, 0), min(ys.max() + pad, img.shape[0]), max(xs.min() - pad, 0), min(xs.max() + pad, img.shape[1])
    return img[y0:y1, x0:x1]
