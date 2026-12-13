"""Static repository hygiene and unidirectional package-boundary guard tests."""
import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CJK_RE = re.compile(r'[\u4e00-\u9fff]')


def _imported_roots(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding='utf-8'), filename=str(py_path))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split('.')[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split('.')[0])
    return roots


def _top_level_imported_roots(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding='utf-8'), filename=str(py_path))
    roots: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split('.')[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split('.')[0])
    return roots


class BoundariesAndHygiene(unittest.TestCase):
    """Enforce zero CJK leakage and strict unidirectional dependencies across anyto / anyflip / anytask."""

    def test_zero_cjk_characters_across_repo(self):
        bad = []
        scan_roots = ('README.md', 'CHANGELOG.md', 'docs', 'anyto', 'anyflip', 'anytask', 'paper', 'web', 'tests', 'configs', 'scripts', 'skills')
        for name in scan_roots:
            base = ROOT / name
            if not base.exists():
                continue
            paths = [base] if base.is_file() else [
                p for p in base.rglob('*')
                if p.is_file() and p.suffix in ('.py', '.md', '.html', '.js', '.css', '.json', '.sh', '.tex')
                and 'vendor' not in p.parts and '__pycache__' not in p.parts
            ]
            for p in paths:
                if CJK_RE.search(p.read_text(encoding='utf-8', errors='ignore')):
                    bad.append(str(p.relative_to(ROOT)))
        self.assertEqual(bad, [])

    def test_trilogy_unidirectional_import_contract(self):
        """Enforce: anyto <- {anyflip, anytask}, zero cross-imports between anyflip & anytask."""
        if (ROOT / 'anyto').is_dir():
            for p in (ROOT / 'anyto').rglob('*.py'):
                if '__pycache__' in p.parts:
                    continue
                imps = _imported_roots(p)
                forbidden = {'anyflip', 'anytask', 'web', 'torch', 'mjlab', 'onnx', 'onnxruntime'}
                self.assertEqual(imps & forbidden, set(), f'Forbidden import in {p.relative_to(ROOT)}: {imps & forbidden}')
                if p.name in ('dynamics.py', 'nlp.py', 'robot.py', 'math.py', 'collocation.py', 'ik.py'):
                    top = _top_level_imported_roots(p)
                    heavy = {'mujoco', 'PIL', 'imageio_ffmpeg'}
                    self.assertEqual(top & heavy, set(), f'Top-level heavy import in {p.relative_to(ROOT)}: {top & heavy}')
        if (ROOT / 'anyflip').is_dir():
            for p in (ROOT / 'anyflip').rglob('*.py'):
                if '__pycache__' in p.parts:
                    continue
                imps = _imported_roots(p)
                self.assertEqual(imps & {'anytask', 'web'}, set(), f'anyflip imported forbidden pkg in {p.relative_to(ROOT)}')
        if (ROOT / 'anytask').is_dir():
            for p in (ROOT / 'anytask').rglob('*.py'):
                if '__pycache__' in p.parts:
                    continue
                imps = _imported_roots(p)
                self.assertEqual(imps & {'anyflip', 'web'}, set(), f'anytask imported forbidden pkg in {p.relative_to(ROOT)}')
            # Legacy ACP / PPO modules must remain deleted (unified BlinkMimic 2 only)
            for dead in ('acp.py', 'acp_prior.py', 'ppo.py', 'env.py'):
                self.assertFalse((ROOT / 'anytask/mimic' / dead).exists(), f'Legacy module still present: {dead}')

    def test_zero_forbidden_legacy_tokens_or_domains(self):
        """Guard against stale legacy APIs or deprecated external domains across live code and tests."""
        needles = (
            'ziqi.' + 'fan',
            'solve_' + 'legacy',
            'anytask.mimic.' + 'acp',
            'anytask.mimic.' + 'ppo',
        )
        bad = []
        for sub in ('anyto', 'anyflip', 'anytask', 'web', 'tests', 'scripts', 'skills'):
            base = ROOT / sub
            if not base.exists():
                continue
            for p in base.rglob('*'):
                if not p.is_file() or p.suffix not in ('.py', '.js', '.html', '.css', '.sh', '.md'):
                    continue
                if 'vendor' in p.parts or '__pycache__' in p.parts:
                    continue
                txt = p.read_text(encoding='utf-8', errors='ignore')
                for nd in needles:
                    if nd in txt:
                        bad.append((str(p.relative_to(ROOT)), nd))
        self.assertEqual(bad, [])

    def test_zero_robot_coupling_in_generic_layers(self):
        """Generic solver/mimic/adapter layers must never hardcode robot names, body/joint names, or task branches."""
        pat_robot = re.compile(r"""['"](g1|beni|l2w|l2|as2w|as2|tron2_wf|tron2_sf)['"]""")
        pat_body = re.compile(
            r'\b(pelvis|ankle_roll|wrist_yaw|left_palm|right_palm|hand_point_contact|'
            r'hip_pitch|knee_joint|shoulder_pitch|elbow_joint|torso_link|cat_|beni_|LW_Link|RW_Link)\b'
        )
        pat_task = re.compile(r'\b(?:if|elif)\s+task\s*==')
        generic_roots = (
            ROOT / 'anyto',
            ROOT / 'anyflip' / 'to',
            ROOT / 'anyflip' / 'mimic',
            ROOT / 'anytask' / '__init__.py',
            ROOT / 'anytask' / 'robots.py',
            ROOT / 'anytask' / 'apparatus',
            ROOT / 'anytask' / 'mimic',
        )
        bad = []
        for entry in generic_roots:
            files = [entry] if entry.is_file() else [
                p for p in entry.rglob('*.py')
                if '__pycache__' not in p.parts and (ROOT / 'anyto' / 'bench') not in p.parents
            ]
            for p in files:
                txt = p.read_text(encoding='utf-8')
                for label, pat in (('robot', pat_robot), ('body/joint', pat_body), ('task-if', pat_task)):
                    if (m := pat.search(txt)):
                        bad.append((str(p.relative_to(ROOT)), label, m.group(0)))
        self.assertEqual(bad, [], f'Robot/task coupling found in generic layer: {bad}')


if __name__ == '__main__':
    unittest.main()
