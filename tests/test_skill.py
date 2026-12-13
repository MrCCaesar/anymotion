"""Validation tests for the bundled AnyMotion Agent Skill (`skills/anymotion/`)."""
import ast
import re
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = ROOT / 'skills' / 'anymotion'
SKILL_MD = SKILL_DIR / 'SKILL.md'
CJK_RE = re.compile(r'[\u4e00-\u9fff]')


class TestAnyMotionSkill(unittest.TestCase):
    def test_skill_structure_and_frontmatter(self):
        self.assertTrue(SKILL_MD.is_file(), f'Missing {SKILL_MD}')
        text = SKILL_MD.read_text(encoding='utf-8')
        self.assertTrue(text.startswith('---\n'), 'SKILL.md must begin with YAML frontmatter')
        end = text.index('\n---\n', 4)
        fm = text[4:end]
        self.assertRegex(fm, r'(?m)^name:\s+anymotion\s*$')
        self.assertRegex(fm, r'(?m)^description:\s+')

        # All relative markdown links in SKILL.md must resolve to existing files.
        links = re.findall(r'\]\((\./[^)]+)\)', text)
        self.assertGreater(len(links), 0)
        for link in links:
            target = (SKILL_DIR / link).resolve()
            self.assertTrue(target.exists(), f'Broken link in SKILL.md: {link}')

    def test_reference_repo_paths_exist(self):
        ref = (SKILL_DIR / 'references' / 'robots_and_examples.md').read_text(encoding='utf-8')
        for rel in re.findall(r'`((?:anyto|anyflip|anytask|assets)/[^`*<>]+\.(?:py|json))`', ref):
            self.assertTrue((ROOT / rel).is_file(), f'Referenced repo path missing: {rel}')

    def test_reference_python_snippets_parse(self):
        api_md = (SKILL_DIR / 'references' / 'motion_spec_api.md').read_text(encoding='utf-8')
        blocks = re.findall(r'```python\n(.*?)```', api_md, re.S)
        self.assertGreaterEqual(len(blocks), 4)
        for idx, code in enumerate(blocks):
            if '...' in code:
                continue
            ast.parse(textwrap.dedent(code), filename=f'motion_spec_api.md#block{idx}')

    def test_skill_zero_cjk_and_private_domains(self):
        bad_cjk = []
        bad_dom = []
        private_dom = 'ziqi.' + 'fan'
        for p in SKILL_DIR.rglob('*'):
            if p.is_file() and p.suffix in ('.md', '.py', '.json', '.sh') and '__pycache__' not in p.parts:
                txt = p.read_text(encoding='utf-8', errors='ignore')
                if CJK_RE.search(txt):
                    bad_cjk.append(str(p.relative_to(ROOT)))
                if private_dom in txt:
                    bad_dom.append(str(p.relative_to(ROOT)))
        self.assertEqual(bad_cjk, [])
        self.assertEqual(bad_dom, [])

    def test_reference_documents_all_clearance_modes_and_valid_exports(self):
        api_md = (SKILL_DIR / 'references' / 'motion_spec_api.md').read_text(encoding='utf-8')
        for mode in ("'nodes'", "'mid'", "'both'", "'interior'", "'all'"):
            self.assertIn(mode, api_md, f'ClearanceSpec mode {mode} missing from motion_spec_api.md')
        import anyto
        import anyto.unified
        import anyto.viz
        mod_map = {'anyto': anyto, 'anyto.unified': anyto.unified, 'anyto.viz': anyto.viz}
        for code in re.findall(r'```python\n(.*?)```', api_md, re.S):
            if '...' in code:
                continue
            tree = ast.parse(textwrap.dedent(code))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module in mod_map:
                    mod = mod_map[node.module]
                    for alias in node.names:
                        self.assertTrue(
                            hasattr(mod, alias.name),
                            f'{node.module}.{alias.name} referenced in motion_spec_api.md does not exist',
                        )


if __name__ == '__main__':
    unittest.main()
