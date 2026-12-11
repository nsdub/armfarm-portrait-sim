"""The drawing cell in MuJoCo: a UFactory Lite6 (MuJoCo Menagerie, as bundled by viam-labs/viam-mujoco-sim)
with a marker on its flange, a sheet of paper on the table, and an overview camera.

draw(strokes) drives the arm through every stroke with the arm's own position servos (physics steps, not
teleports), records where the pen tip really went, and leaves ink wherever the tip touched the paper.
"""

from pathlib import Path

import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"
LITE6 = ASSETS / "ufactory_lite6" / "lite6.xml"

PAPER_CENTER = np.array([0.27, 0.0])  # m, in front of the arm
PAPER_HALF = (0.075, 0.075)  # a 150 x 150 mm sheet
PAPER_TOP = 0.001  # m: a 1 mm sheet on the table (z 0)
PEN_LEN = 0.10  # m from the flange to the marker's tip
LIFT = 0.012  # m the pen rises between strokes
INK_CONTACT = 0.0015  # m: the tip within this of the paper leaves ink
SPEED = 0.06  # m/s pen speed while drawing
HOP_SPEED = 0.12  # m/s between strokes


def build_model():
    spec = mujoco.MjSpec.from_file(str(LITE6))
    wb = spec.worldbody
    wb.add_light(pos=[0.3, 0, 1.5], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.01], rgba=[0.55, 0.45, 0.35, 1])
    wb.add_geom(name="paper", type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[PAPER_HALF[0], PAPER_HALF[1], PAPER_TOP / 2],
                pos=[PAPER_CENTER[0], PAPER_CENTER[1], PAPER_TOP / 2], rgba=[1, 1, 1, 1])
    wb.add_camera(name="overview", pos=[0.75, -0.55, 0.55], xyaxes=[0.6, 0.8, 0, -0.35, 0.26, 0.9])
    flange = spec.site("attachment_site").parent
    site = spec.site("attachment_site")
    # the marker: a holder and a pen pointing out of the flange along its z axis
    flange.add_geom(name="pen", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.007, PEN_LEN / 2],
                    pos=list(np.array(site.pos) + [0, 0, PEN_LEN / 2]), rgba=[0.1, 0.2, 0.8, 1],
                    contype=0, conaffinity=0)
    flange.add_site(name="pen_tip", pos=list(np.array(site.pos) + [0, 0, PEN_LEN]), size=[0.002, 0, 0])
    for b in spec.bodies:  # the real xArm controllers compensate gravity; so do these servos
        if b.name and b.name != "world":
            b.gravcomp = 1
    model = spec.compile()
    return model


class Cell:
    def __init__(self):
        self.m = build_model()
        self.d = mujoco.MjData(self.m)
        self.tip = self.m.site("pen_tip").id
        self.arm_dof = 6
        self.reset()

    def reset(self):
        mujoco.mj_resetDataKeyframe(self.m, self.d, self.m.key("home").id)
        mujoco.mj_forward(self.m, self.d)

    # ---- inverse kinematics on a scratch copy (the arm itself only ever gets ctrl targets) ----
    def ik(self, target, q0):
        """Joint angles that put the pen tip at target with the pen pointing straight down: from q0 first, then
        from home if that does not converge."""
        best = None
        for seed in (q0, self.m.key("home").qpos[:6]):
            q, err = self._ik(target, seed)
            if best is None or err < best[1]:
                best = (q, err)
            if err < 1e-4:
                break
        return best[0]

    def _ik(self, target, q0):
        d = mujoco.MjData(self.m)
        d.qpos[:6] = q0
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        err = np.inf
        for _ in range(200):
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_comPos(self.m, d)
            p = d.site_xpos[self.tip]
            R = d.site_xmat[self.tip].reshape(3, 3)
            e_p = target - p
            e_r = np.cross(R[:, 2], np.array([0, 0, -1.0]))  # pen axis (site z) toward -z
            err = np.linalg.norm(e_p) + 0.01 * np.linalg.norm(e_r)
            if np.linalg.norm(e_p) < 1e-5 and np.linalg.norm(e_r) < 1e-4:
                break
            mujoco.mj_jacSite(self.m, d, jp, jr, self.tip)
            J = np.vstack([jp[:, :6], jr[:, :6]])
            e = np.concatenate([e_p, e_r])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            n = np.linalg.norm(dq)
            if n > 0.2:
                dq *= 0.2 / n
            d.qpos[:6] += dq
            for i in range(6):
                lo, hi = self.m.jnt_range[i]
                d.qpos[i] = np.clip(d.qpos[i], lo, hi)
        return d.qpos[:6].copy(), err

    def tip_pos(self):
        return self.d.site_xpos[self.tip].copy()

    def step_to(self, q, seconds, on_step=None):
        """Ramp the servo targets to q over seconds of sim time, stepping physics."""
        q_from = self.d.ctrl[:6].copy()
        n = max(1, int(seconds / self.m.opt.timestep))
        for k in range(1, n + 1):
            self.d.ctrl[:6] = q_from + (q - q_from) * (k / n)
            mujoco.mj_step(self.m, self.d)
            if on_step:
                on_step()

    def settle(self, seconds=0.15, on_step=None):
        for _ in range(int(seconds / self.m.opt.timestep)):
            mujoco.mj_step(self.m, self.d)
            if on_step:
                on_step()


def paper_point(u, v):
    """Picture mm (u right, v up, origin at the centre) to world metres: the picture faces someone at -x."""
    return np.array([PAPER_CENTER[0] + v / 1000.0, PAPER_CENTER[1] - u / 1000.0])


def densify(stroke, step_mm=1.5):
    out = [np.asarray(stroke[0], float)]
    for p in stroke[1:]:
        p = np.asarray(p, float)
        n = max(1, int(np.ceil(np.linalg.norm(p - out[-1]) / step_mm)))
        a = out[-1]
        out += [a + (p - a) * (k / n) for k in range(1, n + 1)]
    return out


def draw(cell, strokes, on_frame=None, frame_every_s=0.1, progress=None):
    """Draw every stroke. Returns (ink, samples): ink is a list of traced polylines in picture mm (where the tip
    touched the paper), samples is [(planned_uv, tip_xyz)] taken at every pen-down waypoint after it settled."""
    ink, samples, cur = [], [], []
    q = cell.d.qpos[:6].copy()
    cell.d.ctrl[:6] = q
    dt = cell.m.opt.timestep
    clock = {"t": 0.0, "next": 0.0}
    down_z = PAPER_TOP - 0.0003  # aim a hair into the paper: the pen is a marker, it presses lightly

    def tick():
        clock["t"] += dt
        p = cell.tip_pos()
        touching = p[2] <= PAPER_TOP + INK_CONTACT
        if touching:
            u = -(p[1] - PAPER_CENTER[1]) * 1000
            v = (p[0] - PAPER_CENTER[0]) * 1000
            if not cur or np.hypot(cur[-1][0] - u, cur[-1][1] - v) > 0.3:
                cur.append((u, v))
        elif cur:
            ink.append(np.array(cur))
            cur.clear()
        if on_frame and clock["t"] >= clock["next"]:
            clock["next"] = clock["t"] + frame_every_s
            on_frame(ink + ([np.array(cur)] if len(cur) > 1 else []))

    def go(xy, z, speed):
        nonlocal q
        target = np.array([xy[0], xy[1], z])
        dist = np.linalg.norm(target - cell.tip_pos())
        q = cell.ik(target, q)
        cell.step_to(q, min(max(dist / speed, 0.01), 3.0), tick)

    for i, s in enumerate(strokes):
        if progress:
            progress(i, len(strokes))
        pts = densify(s)
        start = paper_point(*pts[0])
        go(start, PAPER_TOP + LIFT, HOP_SPEED)
        go(start, down_z, SPEED / 2)
        for uv in pts:
            go(paper_point(*uv), down_z, SPEED)
            cell.settle(0.03, tick)  # the servos catch up before the tip is measured
            samples.append((np.asarray(uv), cell.tip_pos()))
        go(paper_point(*pts[-1]), PAPER_TOP + LIFT, SPEED)
    cell.settle(0.1, tick)
    if cur:
        ink.append(np.array(cur))
    if progress:
        progress(len(strokes), len(strokes))
    return ink, samples


def judge(samples, xy_tol_mm=2.0, z_tol_mm=1.5):
    """PASS when every pen-down waypoint's real tip was within xy_tol_mm of the planned point and within
    z_tol_mm of the paper's surface."""
    xy, z = [], []
    for uv, p in samples:
        want = paper_point(*uv)
        xy.append(np.hypot(*(p[:2] - want)) * 1000)
        z.append(abs(p[2] - PAPER_TOP) * 1000)
    worst_xy, worst_z = (max(xy) if xy else float("inf")), (max(z) if z else float("inf"))
    worst_xy, worst_z = float(worst_xy), float(worst_z)
    ok = bool(samples) and worst_xy <= xy_tol_mm and worst_z <= z_tol_mm
    return ok, {"points": len(samples), "worst_xy_mm": round(worst_xy, 3), "worst_z_mm": round(worst_z, 3),
                "mean_xy_mm": round(float(np.mean(xy)), 3) if xy else None,
                "xy_tol_mm": xy_tol_mm, "z_tol_mm": z_tol_mm}
