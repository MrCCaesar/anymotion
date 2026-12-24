"""MuJoCo joint replay and synchronized plots for the two-pole experiment."""

from pathlib import Path

import mujoco as mj
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, findfont
from PIL import Image, ImageDraw, ImageFont

from anytask import save_studio_mp4

INK, LEFT, RIGHT, GREEN = '#152942', '#1168bf', '#db561f', '#098273'


def chart(tr, events):
    t = tr['t']
    fig = Figure(figsize=(6.4, 7.2), dpi=100, facecolor='white')
    canvas = FigureCanvasAgg(fig)
    fig.subplots_adjust(left=0.13, right=0.95, top=0.81, bottom=0.09, hspace=0.72)
    axes = fig.subplots(3, 1, sharex=True)
    fig.text(0.07, 0.94, 'G1    /    Pole to pole', color=INK, size=20, weight='bold')
    fig.text(0.07, 0.90, 'AnyTO     •     Full-body solution     /     250 Hz', color='#536b80', size=11)
    data = (
        ('Vertical force   /   N', tr['fz_N'], ('Left', 'Right')),
        ('Sole clearance   /   cm', 100 * tr['gap_m'], ('Left', 'Right')),
        ('Center of mass   /   m', tr['com'], ('X', 'Y', 'Z')),
    )
    for ax, (title, values, names) in zip(axes, data):
        for i, event in enumerate(events):
            a, b = event['start_s'], event['end_s']
            air = max(event['caps']) < 0
            if air:
                ax.axvspan(a, b, color='#daf3ed', lw=0)
            if i:
                ax.axvline(a, color=GREEN, ls=':', lw=1)
            if ax is axes[0]:
                ax.text(
                    (a + b) / 2,
                    0.94,
                    'Flight' if air else f'Pole {max(event["caps"])}',
                    transform=ax.get_xaxis_transform(),
                    ha='center',
                    va='top',
                    color=GREEN,
                    size=9,
                )
        for y, label, color, style in zip(values.T, names, (LEFT, RIGHT, GREEN), ('-', '--', '-')):
            ax.plot(t, y, label=label, color=color, ls=style, lw=2)
        ax.set_title(title, loc='left', fontsize=12, weight='bold', color=INK, pad=10)
        ax.legend(loc='lower right', ncol=len(names), bbox_to_anchor=(1.02, 1), frameon=False, fontsize=9)
        ax.set_xlim(0, t[-1])
        ax.set_ylim(min(0.0, values.min()) - 0.04 * values.max(), values.max() * (1.33 if ax is axes[0] else 1.09))
        ax.grid(axis='y', color='#dfe7ec', lw=0.7)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=10, colors='#536b80', pad=6)
    axes[-1].set_xlabel('Time   /   s', color=INK)
    canvas.draw()
    return fig, Image.fromarray(np.asarray(canvas.buffer_rgba())).convert('RGB'), [a.bbox for a in axes]


def render(r, xml: Path, tr, events, out: Path):
    """Half-speed replay. Cursor positions follow the same samples as the joints."""
    fig, graph, boxes = chart(tr, events)
    fig.savefig(out / 'diagnostics.png', dpi=200)
    font = ImageFont.truetype(findfont(FontProperties(weight='bold')), 18)
    model = mj.MjModel.from_xml_path(str(xml))
    d, cam = mj.MjData(model), mj.MjvCamera()
    cam.lookat[:] = [0.55, 0.11, 1.49]
    cam.azimuth, cam.elevation, cam.distance = 112, -9, 4.24
    fps, times = 30, tr['t']
    indices = np.rint(
        np.interp(np.linspace(0, times[-1], 1 + round(2 * fps * times[-1])), times, np.arange(len(times)))
    ).astype(int)
    peak = np.argmax(tr['gap_m'].min(axis=1))
    frames = []
    with mj.Renderer(model, 720, 640) as renderer:
        for i in indices:
            d.qpos[:] = r.q_to_mj(tr['Q'][i])
            mj.mj_forward(model, d)
            renderer.update_scene(d, camera=cam)
            frame = Image.new('RGB', (1280, 720))
            frame.paste(Image.fromarray(renderer.render()))
            frame.paste(graph, (640, 0))
            draw = ImageDraw.Draw(frame)
            for box in boxes:
                x = 640 + box.x0 + box.width * times[i] / times[-1]
                draw.line((x, 720 - box.y1, x, 720 - box.y0), fill=INK, width=2)
            draw.rounded_rectangle((23, 23, 235, 66), radius=8, fill=INK)
            draw.text((39, 33), f'{times[i]:.3f} s   /   0.5x', fill='white', font=font)
            if i == indices[np.argmin(abs(indices - peak))]:
                frame.save(out / 'preview.png')
            frames.append(np.asarray(frame))
    save_studio_mp4([frames[0]] * 12 + frames + [frames[-1]] * 24, out / 'jump.mp4', fps=fps)
