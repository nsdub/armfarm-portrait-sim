import os
import unittest

os.environ.setdefault("MUJOCO_GL", "cgl" if os.uname().sysname == "Darwin" else "egl")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from portrait_sim import demo, portrait, sim  # noqa: E402


class SimTests(unittest.TestCase):
    def test_ik_puts_the_pen_tip_on_target(self):
        cell = sim.Cell()
        target = np.array([0.27, 0.03, sim.PAPER_TOP])
        q = cell.ik(target, cell.d.qpos[:6].copy())
        cell.d.qpos[:6] = q
        import mujoco
        mujoco.mj_forward(cell.m, cell.d)
        self.assertLess(np.linalg.norm(cell.tip_pos() - target), 1e-4)

    def test_a_square_draws_within_tolerance(self):
        cell = sim.Cell()
        square = [np.array([[-20, -20], [20, -20], [20, 20], [-20, 20], [-20, -20]], float)]
        ink, samples = sim.draw(cell, square)
        ok, stats = sim.judge(samples)
        self.assertTrue(ok, stats)
        self.assertTrue(ink and len(ink[0]) > 50)

    def test_judge_fails_a_pen_off_the_paper(self):
        far = [(np.array([0.0, 0.0]), np.array([sim.PAPER_CENTER[0], sim.PAPER_CENTER[1], 0.02]))]
        ok, stats = sim.judge(far)
        self.assertFalse(ok)
        self.assertFalse(sim.judge([])[0])

    def test_sample_face_plans_strokes(self):
        strokes, _ = portrait.portrait_strokes(cv2.imread(str(demo.SAMPLE)), demo.WIDTH_MM, demo.MAX_POINTS)
        self.assertGreater(len(strokes), 0)


if __name__ == "__main__":
    unittest.main()
