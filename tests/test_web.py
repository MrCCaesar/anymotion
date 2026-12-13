"""Repository hygiene self-checks (stdlib only): .venv/bin/python -m unittest discover tests.
- Verifies unique task IDs and valid start/end stances across all 8 robot configs
- Verifies MJCF model files and asset directory structure
- Verifies referenced internal repository file paths exist"""
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROBOTS = ('l2w', 'l2', 'as2w', 'as2', 'beni', 'tron2_wf', 'tron2_sf', 'g1')


def _load_spec(path: Path) -> dict:
    spec = json.loads(path.read_text())
    if 'extends' in spec:
        base = _load_spec(ROOT / spec['extends'])
        for k, v in spec.items():
            if k == 'extends':
                continue
            base[k] = {**base[k], **v} if isinstance(v, dict) and isinstance(base.get(k), dict) else v
        return base
    return spec


class Targets(unittest.TestCase):
    def test_targets_match_robot_stances(self):
        for robot in ROBOTS:
            cfg = _load_spec(ROOT / f'anyflip/configs/{robot}.json')
            rows = cfg['targets']
            stances = cfg['stances']
            ids = [r['id'] for r in rows]
            self.assertEqual(len(ids), len(set(ids)), robot)
            for r in rows:
                self.assertIn(r['start'], stances, (robot, r['id']))
                self.assertIn(r['end'], stances, (robot, r['id']))
        self.assertEqual(len(_load_spec(ROOT / 'anyflip/configs/l2w.json')['targets']), 104)

    def test_robot_model_files_exist(self):
        assets_dirs = {p.name for p in (ROOT / 'assets').iterdir() if p.is_dir()}
        self.assertEqual(assets_dirs, set(ROBOTS))
        for robot in ROBOTS:
            spec = _load_spec(ROOT / f'anyflip/configs/{robot}.json')
            self.assertNotIn('urdf', spec, robot)
            self.assertTrue((ROOT / spec['mjcf']).exists(), spec['mjcf'])
            entries = {p.name for p in (ROOT / 'assets' / robot).iterdir()}
            self.assertEqual(entries - {'robot_gym.json'}, {'meshes', 'mjcf', 'robot.json'}, robot)


class Hygiene(unittest.TestCase):
    PATH = re.compile(r"""['"]((?:anyto|anyflip|anytask|web|data|assets|scripts)/[\w./\-]+\.(?:py|json|sh|js|xml|urdf|css|html))['"]""")

    def test_referenced_files_exist(self):
        missing = set()
        for sub in ('anyto', 'anyflip', 'anytask', 'web', 'scripts'):
            for p in (ROOT / sub).rglob('*'):
                if p.suffix in ('.py', '.sh', '.js') and p.is_file() and 'vendor' not in p.parts:
                    for m in self.PATH.findall(p.read_text(errors='ignore')):
                        if m != 'data/site.js' and not (ROOT / m).exists():
                            missing.add((str(p.relative_to(ROOT)), m))
        self.assertEqual(sorted(missing), [])

    def test_live_js_goal_uses_joint_velocity(self):
        src = (ROOT / 'web/src/live.js').read_text()
        self.assertIn('0.1 * ref.at(t, 13 + J + i)', src)

    def test_live_js_uses_galilean_relative_grip_damping_and_strict_hist(self):
        import tempfile
        import numpy as np
        from web.builders.anytask_data import EXT_SPECS, _build_one_ext

        src = (ROOT / 'web/src/live.js').read_text()
        self.assertIn('gAncPrev', src)
        self.assertIn('!Number.isInteger(spec.hist) || spec.hist < 1', src)
        self.assertIn('((p[k] - pr[k]) - (anc[k] - ap[k])) / this.phyDt', src)
        self.assertIn("no 'hist'", (ROOT / 'web/builders/anytask_data.py').read_text())
        # Zero file:// / .mesh.js / bundle.js fallback artifacts in web builders & src
        for sub in ('web/src', 'web/builders'):
            for p in (ROOT / sub).rglob('*'):
                if p.is_file() and p.suffix in ('.js', '.html', '.py') and 'vendor' not in p.parts:
                    txt = p.read_text(encoding='utf-8', errors='ignore')
                    self.assertNotIn('file://', txt, str(p.relative_to(ROOT)))
                    self.assertNotIn('.mesh.js', txt, str(p.relative_to(ROOT)))
                    self.assertNotIn('bundle.js', txt, str(p.relative_to(ROOT)))
        build_src = (ROOT / 'web/build.py').read_text()
        self.assertNotIn('.mesh.js', build_src)

        # Strict hist contract on synthetic temp pack (no reliance on stale outputs/anytask/mimic on disk)
        sp = next(x for x in EXT_SPECS if x['id'] == 'wallflip')
        minimal_xml = '<mujoco><worldbody><geom type="plane" size="5 5 0.1"/><geom type="box" pos="0 0 0.5" size="0.2 0.2 0.2"/></worldbody></mujoco>'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ext_root = root / 'tasks'
            tdir = ext_root / sp['dirs'][0]
            wdir = root / 'mimic' / sp['id'] / 'web_mimic'
            tdir.mkdir(parents=True)
            wdir.mkdir(parents=True)
            (tdir / 'receipt.json').write_text(json.dumps({'solver': {'ok': True, 'iters': 10}, 'audit_250hz': {}}))
            (tdir / sp['xml']).write_text(minimal_xml)
            Q = np.zeros((4, 10), dtype=float)
            Q[:, 6] = 1.0  # xyzw unit quat
            np.savez(tdir / sp['npz'], t=np.linspace(0.0, 0.06, 4), Q=Q)
            (wdir / 'policy.onnx').write_bytes(b'ONNX_DUMMY')
            (wdir / 'scene.xml').write_text(minimal_xml)
            (wdir / 'cpu_eval.json').write_text(json.dumps({'tracked_full': True}))

            for bad_spec in ({}, {'hist': None}, {'hist': 0}, {'hist': -2}, {'hist': '4'}):
                (wdir / 'policy_spec.json').write_text(json.dumps(bad_spec))
                with self.assertRaises(ValueError, msg=f'expected ValueError for {bad_spec}'):
                    _build_one_ext(ext_root, sp)

            for good_hist in (1, 4):
                (wdir / 'policy_spec.json').write_text(json.dumps({'hist': good_hist, 'task': sp['id']}))
                res = _build_one_ext(ext_root, sp)
                self.assertIsNotNone(res)
                _, _, _, live_files, item = res
                self.assertIn(f"live/mimic/{sp['id']}/meta.json", live_files)
                self.assertIsNotNone(item['mimicLive'])

    def test_seo_robots_and_no_dead_assets(self):
        html = (ROOT / 'web/src/index.html').read_text(encoding='utf-8')
        robots = (ROOT / 'web/src/robots.txt').read_text(encoding='utf-8')
        self.assertNotIn('noindex', html)
        self.assertNotIn('nofollow', html)
        self.assertIn('property="og:image" content="https://fan-ziqi.github.io/anymotion/media/anymotion_hero.webp"', html)
        self.assertIn('name="twitter:card" content="summary_large_image"', html)
        self.assertIn('Allow: /', robots)
        self.assertNotIn('Disallow: /', robots)
        self.assertFalse((ROOT / 'web/src/anyflip.svg').exists())
        self.assertNotIn('>6</span> of <span data-k="taskCount">15</span>', html)
        self.assertNotIn('?v=48', html)

    def test_site_js_totals_ablation_and_clipboard(self):
        src = (ROOT / 'web/src/site.js').read_text(encoding='utf-8')
        self.assertNotIn('?v=48', src)
        self.assertIn("sum('envOver')", src)
        self.assertNotIn("'1.6e−10'", src)
        self.assertIn('Math.min(1, got / total)', src)
        self.assertIn('clips/${row.asset}.js${VQ}', src)
        self.assertIn('navigator.clipboard', src)
        self.assertIn('try {', src[src.index('navigator.clipboard') - 120:src.index('navigator.clipboard')])
        # Unified 7-row ablation parity, Pin-SX-C columns, 32 held-out DR rollouts, and RefTrackGoal primitive
        for k in ('full', 'no_motor_env', 'no_interior', 'no_off_sym', 'no_ori', 'no_land', 'none'):
            self.assertIn(f"'{k}'", src)
        self.assertIn('Pin-SX-C', src)
        self.assertIn('32 held-out DR rollouts', src)
        self.assertNotIn('rsl_rl', src)
        self.assertIn('RefTrackGoal', (ROOT / 'web/builders/anyto_data.py').read_text(encoding='utf-8'))

    def test_data_parity_proofs_and_unified_margins(self):
        from anyto.unified.spec import DimensionlessCostCfg
        from web.builders.anyflip_data import pack_tn, unified_tn_defaults
        from web.builders.anytask_data import EXT_SPECS, _ext_metrics
        from web.builders.anyto_data import collect_anyto

        anyto = collect_anyto()
        proofs = anyto['proofs']
        self.assertEqual(len(proofs), 34)
        self.assertEqual(proofs[0]['id'], 'I01')
        self.assertEqual(proofs[-1]['id'], 'I34')
        self.assertEqual(anyto['proofSummary']['sympy'], 28)
        self.assertEqual(anyto['proofSummary']['range'], 'I01–I34')
        anyto_blob = json.dumps(anyto)
        self.assertIn('anyto/refine.py', anyto_blob)
        self.assertIn('anyto/audit.py', anyto_blob)
        self.assertIn('1.77', anyto_blob)
        self.assertIn('4.95-rev', anyto_blob)
        self.assertNotIn('1.75–1.96', anyto_blob)
        self.assertNotIn('4.55-rev', anyto_blob)
        self.assertNotIn('4.63-rev', anyto_blob)
        clr_prim = next(p for p in anyto['unified']['primitives'] if p['kind'] == 'Clearances')
        self.assertIn('all', clr_prim['spec'])

        specs_by_id = {sp['id']: sp for sp in EXT_SPECS}
        self.assertIn('4.95', specs_by_id['diving']['summary'])
        self.assertNotIn('4.55', specs_by_id['diving']['summary'])
        self.assertIn('2.71 m gap', specs_by_id['halfpipe']['summary'])
        self.assertNotIn('2.35 m gap', specs_by_id['halfpipe']['summary'])

        cfg = DimensionlessCostCfg()
        lim, knee = unified_tn_defaults()
        self.assertEqual(lim, {'tau': cfg.tau_margin, 'vel': cfg.vel_margin, 'env': cfg.env_margin})
        self.assertAlmostEqual(knee, cfg.motor_knee)
        rec = pack_tn(['j0'], [[1.0], [2.0]], [[0.5], [1.0]], [10.0], [10.0], 50.0)
        self.assertEqual(rec['lim'], {'tau': 0.95, 'vel': 0.97, 'env': 0.95})

        # _ext_metrics reads max_self_pen_mm and max_mujoco_self_pen_mm cleanly without silent 0.0
        m1 = dict(_ext_metrics('wallflip', {'solver': {'iters': 10}, 'audit_250hz': {'max_env_pen_mm': 2.5, 'max_self_pen_mm': 1.2}}))
        self.assertEqual(m1['MuJoCo pen (env / self)'], '2.5 / 1.2 mm')
        m2 = dict(_ext_metrics('wallflip', {'solver': {'iters': 10}, 'audit_250hz': {'max_mujoco_env_pen_mm': 3.4, 'max_mujoco_self_pen_mm': 0.8}}))
        self.assertEqual(m2['MuJoCo pen (env / self)'], '3.4 / 0.8 mm')
        m3 = dict(_ext_metrics('wallflip', {'solver': {'iters': 10}, 'audit_250hz': {}}))
        self.assertEqual(m3['MuJoCo pen (env / self)'], '—')

    def test_build_hash_deterministic_and_cache_busting(self):
        from web.build import _apply_build_hash

        f1 = {
            'index.html': b'<link href="site.css?v=__BUILD_HASH__"><script src="site.js?v=__BUILD_HASH__"></script>',
            'site.js': b"const VQ='?v=__BUILD_HASH__';",
            'live.js': b"const VQ='?v=__BUILD_HASH__';",
            'site.css': b'body{color:#000}',
        }
        f2 = dict(f1)
        h1 = _apply_build_hash(f1)
        h2 = _apply_build_hash(f2)
        self.assertEqual(h1, h2)
        self.assertRegex(h1, r'^[0-9a-f]{10}$')
        for k in ('index.html', 'site.js', 'live.js'):
            self.assertNotIn(b'__BUILD_HASH__', f1[k])
            self.assertIn(h1.encode('ascii'), f1[k])

        f3 = dict(f2, **{'site.css': b'body{color:#111}'})
        # Reset entry templates before hashing modified assets
        f3['index.html'] = b'<link href="site.css?v=__BUILD_HASH__">'
        f3['site.js'] = b"const VQ='?v=__BUILD_HASH__';"
        f3['live.js'] = b"const VQ='?v=__BUILD_HASH__';"
        h3 = _apply_build_hash(f3)
        self.assertNotEqual(h1, h3)

    def test_live_worker_hardening_and_ux_contracts(self):
        live = (ROOT / 'web/src/live.js').read_text(encoding='utf-8')
        self.assertNotIn('?v=48', live)
        self.assertIn('w.onerror =', live)
        self.assertIn('w.onmessageerror =', live)
        self.assertIn('MAX_CACHED_ROBOTS = 3', live)
        self.assertIn('entry.model?.delete?.()', live)
        self.assertIn('entry.session?.release?.()', live)
        self.assertIn('pmsmTorqueBounds', live)
        self.assertIn('applyPmsmClip', live)
        self.assertIn('subtreeMass', live)
        self.assertIn('this.maxDz', live)
        self.assertIn('this.maxXy', live)

        viewer = (ROOT / 'web/src/viewer.js').read_text(encoding='utf-8')
        self.assertIn('ptrs = new Map()', viewer)
        self.assertIn('pinch.dist / d', viewer)

        tn = (ROOT / 'web/src/tn.js').read_text(encoding='utf-8')
        self.assertNotIn('.innerHTML', tn)
        self.assertIn('aria-valuenow', tn)
        self.assertIn('peak-preserving', tn)

        html = (ROOT / 'web/src/index.html').read_text(encoding='utf-8')
        self.assertIn('Stage-1 Ref T–N', html)
        self.assertIn('id="navToggle"', html)
        self.assertIn('id="mobileNav"', html)
        for slider_id in ('flipTnB', 'convChart', 'extTnB'):
            m = re.search(rf'id="{slider_id}"[^>]+>', html)
            self.assertIsNotNone(m, slider_id)
            tag = m.group(0)
            self.assertIn('aria-valuemin="0"', tag, slider_id)
            self.assertIn('aria-valuemax="100"', tag, slider_id)
            self.assertIn('aria-valuenow="0"', tag, slider_id)

        css = (ROOT / 'web/src/site.css').read_text(encoding='utf-8')
        self.assertNotIn('.tn-hud { display: none !important; }', css)
        self.assertNotIn('#flipTnBtn, #extTnBtn', css)


if __name__ == '__main__':
    unittest.main()
