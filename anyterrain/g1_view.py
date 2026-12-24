"""Offline multi-course replay with two-foot diagnostics and flight checks."""

import base64
import json
from pathlib import Path

import numpy as np

from .spec import TerrainTask


def compare_g1(folders, output):
    from .view import description, render

    groups = {}
    for p in map(Path, folders):
        task = TerrainTask.read(p / 'config.json')
        kind = task.terrain.kind
        if kind == 'poles':
            label = 'Four poles'
            details = 'Ø 32 cm · 1.10 to 2.10 m elevation · 3.45 m traverse'
        else:
            label, details = description(task.terrain)
        report = json.loads((p / 'verification.json').read_text())
        if report['failures'] or task.robot != 'g1':
            raise ValueError(f'Invalid G1 input: {p}')
        group = groups.setdefault(kind, {'label': label, 'details': details, 'runs': []})
        if not (p / 'ascent.mp4').exists():
            render(p, 20)
        with np.load(p / 'dense.npz') as d:
            trace = np.column_stack(
                [
                    d['time_s'],
                    d['normal_force'],
                    d['support_mask'],
                    d['contact_surface_id'],
                    d['contact_gap'] * 1000,
                    d['pitch_deg'],
                    d['com'][:, 2],
                    100 * d['force_residual'],
                    d['contact_force'][:, 2::3].sum(axis=1) / report['weight_N'],
                ]
            )
        group['runs'].append(
            {
                'name': 'Ordered' if getattr(task.terrain, 'ordered', False) else task.style.preset.title(),
                'minimum': task.style.min_support,
                'data': trace.round(5).tolist(),
                'stats': report,
                'video': base64.b64encode((p / 'ascent.mp4').read_bytes()).decode(),
            }
        )
    page = Path(__file__).with_name('g1_view.html').read_text()
    result = Path(output)
    result.parent.mkdir(parents=True, exist_ok=True)
    result.write_text(page.replace('/*DATA*/', json.dumps(groups, separators=(',', ':'))))
    return result
