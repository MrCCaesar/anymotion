"""AnyFlip: declarative cross-morphology flat-ground acrobatics and axisymmetric world-model imitation."""
from functools import lru_cache
from pathlib import Path
from anyto import Robot, load_robot_spec

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = Path(__file__).resolve().parent / 'configs'
ROBOTS = ('l2w', 'l2', 'as2w', 'as2', 'beni', 'tron2_wf', 'tron2_sf', 'g1')


def config_path(name: str | Path) -> Path:
    p = Path(name)
    return p if p.is_file() else CONFIG_DIR / f'{name}.json'


def load_spec(name: str | Path) -> dict:
    return load_robot_spec(config_path(name), asset_root=ROOT)


@lru_cache(maxsize=16)
def load_robot(name: str, symmetrize: bool = True) -> Robot:
    return Robot(config_path(name), asset_root=ROOT, symmetrize=symmetrize)


__all__ = ['CONFIG_DIR', 'ROBOTS', 'ROOT', 'config_path', 'load_robot', 'load_spec']
