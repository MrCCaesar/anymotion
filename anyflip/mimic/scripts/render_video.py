"""Render recorded evaluation rollouts as a looping grid GIF / MP4 with MuJoCo (EGL)."""
import argparse, os, re, subprocess
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco, numpy as np
from PIL import Image, ImageDraw, ImageFont
from anyflip.mimic.scripts.eval import mat_to_quat
from anyflip.mimic.task import get_robot

FPS_SIM = 50

def scene_xml(robot) -> str:
    xml, mjcf_dir = open(robot.mjcf_path).read(), os.path.dirname(os.path.abspath(robot.mjcf_path))
    xml = re.sub(r'meshdir="([^"]*)"', lambda m: 'meshdir="' + os.path.join(mjcf_dir, m.group(1)) + '/"', xml)
    body = xml[xml.index(f'<body name="{robot.tracked_bodies[0]}"') : xml.index("</worldbody>")]
    ghost = re.sub(r' (contype|conaffinity|group)="[^"]*"', "", re.sub(r' name="([^"]+)"', r' name="ref_\1"', body)).replace("<geom ", '<geom contype="0" conaffinity="0" group="1" ')
    scene = '<light pos="0 0 6" dir="0 0 -1" directional="true" diffuse="0.8 0.8 0.8"/><geom name="floor" type="plane" size="0 0 0.05" material="grid" contype="0" conaffinity="0"/>'
    assets = ('<texture name="grid" type="2d" builtin="checker" rgb1="0.965 0.965 0.972" rgb2="0.925 0.925 0.935" width="512" height="512"/>'
              '<material name="grid" texture="grid" texrepeat="8 8" reflectance="0.03" emission="0.75"/>'
              '<texture name="sky" type="skybox" builtin="gradient" rgb1="1 1 1" rgb2="0.96 0.96 0.97" width="256" height="256"/>')
    xml = xml.replace("</worldbody>", ghost + scene + "</worldbody>").replace("<asset>", "<asset>" + assets, 1)
    return xml if "<visual>" in xml else xml.replace("<asset>", '<visual><global offwidth="1920" offheight="1080"/><quality shadowsize="4096"/></visual>\n<asset>', 1)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("traj"); ap.add_argument("out"); ap.add_argument("--clip", action="append", required=True); ap.add_argument("--robot", type=str, required=True)
    for nm, tp, df in (("--cols", int, 2), ("--seconds", float, 6.0), ("--fps", int, 25), ("--width", int, 320), ("--height", int, 400),
                       ("--distance", float, 3.0), ("--elevation", float, -10.0), ("--az_rel", float, 140.0), ("--lookat_z", float, 0.7),
                       ("--ghost_alpha", float, 0.3), ("--colors", int, 96)): ap.add_argument(nm, type=tp, default=df)
    a = ap.parse_args(); d0 = dict(np.load(a.traj)); names0 = [str(n) for n in d0["names"]]
    robot = get_robot(a.robot); nq = 7 + robot.num_joints; model = mujoco.MjModel.from_xml_string(scene_xml(robot))
    for g in range(model.ngeom):
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or "").startswith("ref_"):
            model.geom_matid[g] = -1; model.geom_rgba[g] = (0.35, 0.65, 1.0, a.ghost_alpha if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else 0.0)
    model.vis.headlight.ambient[:], model.vis.headlight.diffuse[:] = 0.45, 0.55
    data, renderer = mujoco.MjData(model), mujoco.Renderer(model, a.height, a.width)
    try: font = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError: font = ImageFont.load_default()
    assert FPS_SIM % a.fps == 0; stride, n_frames, tiles = FPS_SIM // a.fps, int(round(a.seconds * a.fps)), []
    for spec in a.clip:
        name, *rest = spec.split(":")
        if "@" in name: p_, name = name.split("@"); d = dict(np.load(p_)); names = [str(n) for n in d["names"]]
        else: d, names = d0, names0
        t0, label = (float(rest[0]) if rest else 0.0), (rest[1] if len(rest) > 1 else name)
        c = names.index(name); L = int(d["clip_len"][c]); dead = np.flatnonzero(~d["alive"][:L, c])
        last = int(dead[0]) - 1 if len(dead) else min(L, d["alive"].shape[0]) - 1
        steps = [min(int(round(t0 * FPS_SIM)) + k * stride, last) for k in range(n_frames)]
        w, x, y, z = d["root_quat"][steps[0], c]; cam = mujoco.MjvCamera(); cam.distance, cam.elevation = a.distance, a.elevation
        cam.azimuth, frames = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))) + a.az_rel, []
        for t in steps:
            f = int(d["f"][t, c])
            data.qpos[0:3], data.qpos[3:7], data.qpos[7:nq] = d["root_p"][t, c], d["root_quat"][t, c], d["q"][t, c]
            data.qpos[nq : nq + 3], data.qpos[nq : nq + 2] = d["ref_root_p"][f], d["root_p"][t, c][:2]
            data.qpos[nq + 3 : nq + 7], data.qpos[nq + 7 : 2 * nq] = mat_to_quat(d["ref_root_R"][f]), d["ref_q"][f]
            mujoco.mj_kinematics(model, data); cam.lookat[:] = [data.qpos[0], data.qpos[1], a.lookat_z]; renderer.update_scene(data, camera=cam)
            im = Image.fromarray(renderer.render()); ImageDraw.Draw(im).text((10, a.height - 24), label, fill=(70, 70, 80), font=font); frames.append(im)
        tiles.append(frames)
    rows, out = -(-len(tiles) // a.cols), []
    for k in range(n_frames):
        cv = Image.new("RGB", (a.cols * a.width, rows * a.height), "white")
        for i, fr in enumerate(tiles): cv.paste(fr[k], ((i % a.cols) * a.width, (i // a.cols) * a.height))
        out.append(cv)
    if a.out.endswith(".gif"):
        picks = out[:: max(1, len(out) // 8)]; strip = Image.new("RGB", (picks[0].width, picks[0].height * len(picks)))
        for i, im in enumerate(picks): strip.paste(im, (0, i * im.height))
        pal = strip.quantize(colors=a.colors, method=Image.Quantize.MEDIANCUT)
        q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in out]
        q[0].save(a.out, save_all=True, append_images=q[1:], duration=int(1000 / a.fps), loop=0, optimize=True)
    else:
        W, H = out[0].size
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                              "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", a.out], stdin=subprocess.PIPE)
        for im in out: p.stdin.write(im.tobytes())
        p.stdin.close(); p.wait()
    print(f"{a.out}: {len(out)} frames, {os.path.getsize(a.out) / 1e6:.1f} MB")

if __name__ == "__main__": main()
