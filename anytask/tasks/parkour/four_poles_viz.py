"""Synchronized MuJoCo replay and measured ballistic deviations for four poles."""

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, findfont
from PIL import Image, ImageDraw, ImageFont

from anytask.tasks.parkour.two_poles_viz import GREEN, INK, LEFT, RIGHT, chart


def ballistic_plot(tr, flights, out):
    fig = Figure(figsize=(12.6, 7.5))
    axes = fig.subplots(3, 3, sharex="col")
    fig.subplots_adjust(
        left=0.083, right=0.97, bottom=0.095, top=0.80, wspace=0.25, hspace=0.24
    )
    fig.text(
        0.083,
        0.935,
        "G1    /    Three airborne intervals",
        weight="bold",
        size=18,
        color=INK,
    )
    fig.text(
        0.083,
        0.89,
        "250 Hz     /     Each free-fall reference starts at the first unloaded sample",
        color="#536b80",
        size=11,
    )
    for j, flight in enumerate(flights):
        ix = tr["flight_id"] == j
        t = tr["t"][ix]
        ms = 1000 * (t - t[0])
        pos, ref = tr["com"][ix], tr["ballistic_com"][ix]
        ax = axes[0, j]
        ax.set_title(
            f"Pole {j} to {j + 1}    /    {flight['start_s']:.3f} – {flight['end_s']:.3f} s",
            loc="left",
            pad=12,
            color=INK,
            weight="bold",
            size=11,
        )
        ax.plot(ms, pos[:, 2], lw=3.4, color=LEFT, label="Optimized")
        ax.plot(ms, ref[:, 2], lw=1.7, ls="--", color="#f4ac41", label="Free fall")
        err = 1000 * np.linalg.norm(pos - ref, axis=1)
        force = tr["fz_N"][ix].sum(axis=1)
        for a, y, color, unit in [
            (axes[1, j], err, GREEN, "mm"),
            (axes[2, j], force, RIGHT, "N"),
        ]:
            a.plot(ms, y, color=color, lw=1.8)
            a.fill_between(ms, y, color=color, alpha=0.08)
            a.set_ylim(0, y.max() * 1.38 + 1e-10)
            a.text(
                0.04,
                0.82,
                f"Peak   {y.max():.3f} {unit}",
                color=color,
                transform=a.transAxes,
                weight="bold",
            )
        for a in axes[:, j]:
            a.spines[:].set_visible(False)
            a.tick_params(length=0, pad=6, labelsize=9, colors="#52647b")
            a.grid(axis="y", color="#e3eaf2")
            a.set_xlim(0, ms[-1])
        axes[2, j].set_xlabel("Elapsed time   /   ms", labelpad=9)
    axes[0, 0].legend(frameon=False, loc="upper left", fontsize=8)
    for ax, label in zip(
        axes[:, 0],
        ("CoM height   /   m", "3D error   /   mm", "Total normal force   /   N"),
    ):
        ax.set_ylabel(label, color=INK, labelpad=9)
    fig.savefig(out / "ballistic.png", dpi=150)


def render(r, xml, tr, runs, out):
    """Stream half-speed playback with the measured clock, loads and contact state."""
    fig, graph, boxes = chart(tr, runs)
    fig.savefig(out / "diagnostics.png", dpi=180)
    font = ImageFont.truetype(findfont(FontProperties(weight="bold")), 18)
    model = mj.MjModel.from_xml_path(str(xml))
    d, cam = mj.MjData(model), mj.MjvCamera()
    cam.lookat[:] = [1.76, 0, 1.94]
    cam.azimuth, cam.elevation, cam.distance = 82, -12, 4.6
    t, fps = tr["t"], 30
    ids = np.rint(
        np.interp(
            np.linspace(0, t[-1], 1 + round(2 * fps * t[-1])), t, np.arange(len(t))
        )
    ).astype(int)
    middle = np.flatnonzero(tr["flight_id"] == 1)
    peak = middle[np.argmax(tr["gap_m"][middle].min(axis=1))]
    preview = ids[np.argmin(abs(ids - peak))]
    writer = imageio_ffmpeg.write_frames(
        str(out / "jump.mp4"),
        (1600, 720),
        fps=fps,
        codec="libx264",
        output_params=["-crf", "17", "-threads", "2", "-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        with mj.Renderer(model, 720, 960) as renderer:
            for i in ids:
                d.qpos[:] = r.q_to_mj(tr["Q"][i])
                mj.mj_forward(model, d)
                renderer.update_scene(d, camera=cam)
                frame = Image.new("RGB", (1600, 720))
                frame.paste(Image.fromarray(renderer.render()))
                frame.paste(graph, (960, 0))
                draw = ImageDraw.Draw(frame)
                for box in boxes:
                    x = 960 + box.x0 + box.width * t[i] / t[-1]
                    draw.line((x, 720 - box.y1, x, 720 - box.y0), fill=INK, width=2)
                draw.rounded_rectangle((24, 24, 258, 66), radius=8, fill=INK)
                draw.text(
                    (40, 33), f"{t[i]:.3f} s    /    0.5x", fill="white", font=font
                )
                flight = tr["flight_id"][i]
                if flight >= 0:
                    status = f"Flight  {flight + 1}  /  3"
                else:
                    foot = int(np.argmax(tr["fz_N"][i]))
                    status = f"Pole  {tr['nearest'][i, foot]}     /     {tr['fz_N'][i].sum():.0f} N"
                draw.text(
                    (28, 79), status, fill=GREEN if flight >= 0 else INK, font=font
                )
                if i == preview:
                    frame.save(out / "preview.png")
                for _ in range(13 if i == 0 else 25 if i == ids[-1] else 1):
                    writer.send(frame.tobytes())
    finally:
        writer.close()
