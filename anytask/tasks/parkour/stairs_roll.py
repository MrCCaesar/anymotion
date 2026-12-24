"""AS2W rolling ascent, no prescribed contact switches or footholds."""

from pathlib import Path

from anytask.tasks.parkour import stairs_implicit as base
from anytask.tasks.parkour import stairs_walk as walk

OUT = Path('outputs/anytask/as2w_stairs_walk')
# eps, penalty, iterations, interior dynamics, maximum barrier
LEVELS = (
    (0.08, 150, 180, False, 0.001),
    (0.04, 1100, 145, False, 0.0003),
    (0.008, 3900, 150, False, 0.0001),
    (0.002, 1450, 145, False, 0.000015),
    (0.00065, 470, 145, False, 0.000006),
    (0.00032, 210, 140, False, 0.000002),
    (0.000115, 240, 150, False, 0.000003),
    (0.000046, 220, 150, False, 0.000002),
    (0.000048, 180, 155, False, 0.000004),
    (0.000018, 150, 165, False, 0.000001),
    (0.000011, 180, 155, False, 0.000001),
)

if __name__ == '__main__':
    robot = base.robot('as2w')
    walk.publish(robot, *walk.solve(robot, LEVELS, 60, OUT), out=OUT)
