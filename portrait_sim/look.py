"""How the drawing looks on screen: a 1280 x 720 MuJoCo render from a camera that drifts slowly around the
paper and follows the pen, with the ink drawn on the paper itself (as thin dark capsules lying on the sheet)."""

import cv2
import mujoco
import numpy as np

from . import sim

W, H = 1280, 720
INK_RGBA = np.array([0.06, 0.06, 0.09, 1], np.float32)
INK_RADIUS = 0.0007  # m: a fine marker line
INK_Z = sim.PAPER_TOP + 0.0002


class Look:
    def __init__(self, cell):
        self.cell = cell
        self.r = mujoco.Renderer(cell.m, H, W, max_geom=20000)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        # across the paper from the arm, facing it: the portrait reads upright and the arm draws toward us
        self.cam.distance = 0.5
        self.cam.elevation = -40
        self.cam.azimuth = 180
        self.t = 0
        self.look = np.array([sim.PAPER_CENTER[0], sim.PAPER_CENTER[1], 0.06])

    def _ink(self, ink):
        scn = self.r.scene
        for line in ink:
            if len(line) < 2:
                continue
            pts = [np.array([*sim.paper_point(u, v), INK_Z]) for u, v in line]
            for a, b in zip(pts[:-1], pts[1:]):
                if scn.ngeom >= scn.maxgeom:
                    return
                g = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), INK_RGBA)
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, INK_RADIUS, a, b)
                scn.ngeom += 1

    def frame(self, ink):
        """The scene now, as a BGR image. The camera eases toward the pen tip and turns a little each frame."""
        tip = self.cell.tip_pos()
        self.look += 0.12 * (np.array([tip[0], tip[1], 0.08]) * 0.4 + np.array([sim.PAPER_CENTER[0] - 0.05, sim.PAPER_CENTER[1], 0.07]) * 0.6 - self.look)
        self.cam.lookat[:] = self.look
        self.t += 1
        self.cam.azimuth = 180 + 25 * np.sin(self.t / 90)  # a slow sway, side to side, never behind the arm
        self.r.update_scene(self.cell.d, camera=self.cam)
        self._ink(ink)
        return cv2.cvtColor(self.r.render(), cv2.COLOR_RGB2BGR)
