"""Build custom_env/assets/mjmodel_morph.xml: the 20-motor model with joint ranges
that allow the wheel (ring) configuration, plus one keyframe per form:
home (resting), flat (crawl form), stand (walk form) and ring (roll form).

Why: wheel_robot/ is the same CAD exported in wheel mode (two legs on each side
close into a ring around the body). Fitting the 20-motor model to that shape
reaches it to ~2 mm, but only if the arm4->arm3 joints (joint_x3) may turn the
other way than the walking model allows, and a few other joints go slightly past
their limits. The widened ranges are a guess about the real servos: check them
against the hardware.

Run from the repository root:  python tools/make_morph_model.py
"""
import os
import re

import mujoco
import numpy as np
from scipy.optimize import least_squares, minimize

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "..", "custom_env", "assets")
WHEEL = os.path.join(HERE, "..", "wheel_robot", "assests", "scene.xml")
SRC = os.path.join(ASSETS, "mjmodel.xml")
DST = os.path.join(ASSETS, "mjmodel_morph.xml")
SCENE = os.path.join(ASSETS, "scene_morph.xml")

LEGS = ["", "_2", "_3", "_4"]
LINKS = ["arm4", "arm3", "arm2", "arm1"]
# walking-model leg -> wheel-model leg with the same mount point on the body
LEG_MAP = {0: 1, 1: 0, 2: 3, 3: 2}

NEW_RANGES = {
    # hips: a little past the CAD limits (the ring needs up to 0.26 rad more)
    "joint_1": (-1.5708, 0.35), "joint_2": (-0.35, 1.5708),
    "joint_3": (-0.35, 1.5708), "joint_4": (-1.5708, 0.35),
    # arm5 -> arm4: full turn
    "joint_14": (-3.1416, 3.1416), "joint_24": (-3.1416, 3.1416),
    "joint_34": (-3.1416, 3.1416), "joint_44": (-3.1416, 3.1416),
    # arm4 -> arm3: both directions (walking uses one side, the ring the other)
    "joint_13": (-1.5708, 1.5708), "joint_23": (-1.5708, 1.5708),
    "joint_33": (-1.5708, 1.5708), "joint_43": (-1.5708, 1.5708),
    # arc joints: +-70 deg instead of +-60 deg
    **{f"joint_{i}{k}": (-1.2217, 1.2217) for i in range(1, 5) for k in (1, 2)},
}


def _with_ranges(xml):
    for name, (lo, hi) in NEW_RANGES.items():
        xml, n = re.subn(
            rf'(<joint name="{name}"[^>]*range=")[^"]*(")', rf"\g<1>{lo} {hi}\g<2>", xml
        )
        assert n == 1, name
    return xml


def _link_points(m, d):
    """Geom centres of the leg links, in the body mesh frame (same mesh in both models)."""
    g0 = m.body("part_1").geomadr[0]
    p0, r0 = d.geom_xpos[g0], d.geom_xmat[g0].reshape(3, 3)
    return {
        b + s: (d.geom_xpos[m.body(b + s).geomadr[0]] - p0) @ r0 for s in LEGS for b in LINKS
    }


def fit_ring(m):
    wh = mujoco.MjModel.from_xml_path(WHEEL)
    dh = mujoco.MjData(wh)
    mujoco.mj_forward(wh, dh)
    target = _link_points(wh, dh)
    d = mujoco.MjData(m)
    lo, hi = m.jnt_range[1:].T

    def resid(q):
        d.qpos[7:] = q
        mujoco.mj_forward(m, d)
        cur = _link_points(m, d)
        return np.concatenate(
            [cur[b + LEGS[k]] - target[b + LEGS[h]] for k, h in LEG_MAP.items() for b in LINKS]
        )

    rng = np.random.default_rng(0)
    best = None
    for _ in range(40):
        res = least_squares(resid, rng.uniform(lo, hi), bounds=(lo, hi))
        if best is None or res.cost < best.cost:
            best = res
    rms = np.sqrt(2 * best.cost / (len(best.fun) / 3))
    return best.x, rms


def _mesh_points(m):
    pts = []
    for g in range(m.ngeom):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            a, n = m.mesh_vertadr[m.geom_dataid[g]], m.mesh_vertnum[m.geom_dataid[g]]
            pts.append((g, m.geom_bodyid[g], m.mesh_vert[a:a + n][:: max(1, n // 150)]))
    return pts


def _heights(m, d, pts, q):
    d.qpos[:] = 0
    d.qpos[3] = 1
    d.qpos[7:] = q
    mujoco.mj_forward(m, d)
    return {b: (d.geom_xpos[g] + p @ d.geom_xmat[g].reshape(3, 3).T)[:, 2] for g, b, p in pts}


def fit_flat(m, restarts=40):
    """Lowest posture with the torso level: the crawl form (fits under ~12 cm)."""
    d = mujoco.MjData(m)
    pts = _mesh_points(m)
    torso = m.body("part_1").id
    lo, hi = m.jnt_range[1:].T

    def cost(q):
        z = _heights(m, d, pts, q)
        allz = np.concatenate(list(z.values()))
        torso_clear = z[torso].min() - allz.min()   # legs, not the belly, touch the ground
        pen = sum(max(0.0, -d.contact[i].dist) for i in range(d.ncon))
        return allz.max() - allz.min() + 2 * max(0.0, 0.01 - torso_clear) + 5 * pen

    rng = np.random.default_rng(0)
    home = np.clip(m.key_qpos[m.key("home").id][7:], lo, hi)
    best = None
    for t in range(restarts):
        q0 = home if t == 0 else rng.uniform(lo, hi)
        res = minimize(cost, q0, bounds=list(zip(lo, hi)), method="Powell",
                       options=dict(maxiter=4000))
        if best is None or res.fun < best.fun:
            best = res
    return best.x, best.fun


def fit_stand(m, restarts=80):
    """Four-legged stance with the torso COM 20 cm up over the feet: the walk form."""
    d = mujoco.MjData(m)
    pts = _mesh_points(m)
    torso = m.body("part_1").id
    legs = [[m.body(b + s).id for b in ["arm5", "arm4", "arm3", "arm2", "arm1"]] for s in LEGS]
    lo, hi = m.jnt_range[1:].T

    def cost(q):
        d.qpos[:] = 0
        d.qpos[3] = 1
        d.qpos[7:] = q
        mujoco.mj_forward(m, d)
        pos = {}
        for g, b, p in pts:
            pos.setdefault(b, []).append(d.geom_xpos[g] + p @ d.geom_xmat[g].reshape(3, 3).T)
        pos = {b: np.concatenate(v) for b, v in pos.items()}
        zmin = min(v[:, 2].min() for v in pos.values())
        feet = []
        for leg in legs:
            lp = np.concatenate([pos[b] for b in leg])
            feet.append(lp[np.argmin(lp[:, 2])])
        feet = np.array(feet)
        com = d.subtree_com[torso]
        centre = feet[:, :2].mean(0)
        c = 2000 * np.sum((feet[:, 2] - zmin) ** 2)            # all four feet down
        c += 1000 * (com[2] - zmin - 0.20) ** 2                # torso COM 20 cm up
        c += 5 * max(0.0, 0.03 - (pos[torso][:, 2].min() - zmin))  # belly clear
        c += 50 * np.sum((com[:2] - centre) ** 2)              # COM over the feet
        c += 5 * max(0.0, 0.12 - np.linalg.norm(feet[:, :2] - centre, axis=1).min())
        c += 20 * sum(max(0.0, -d.contact[i].dist) for i in range(d.ncon))
        return c

    rng = np.random.default_rng(1)
    best = None
    for _ in range(restarts):
        res = minimize(cost, rng.uniform(lo, hi), bounds=list(zip(lo, hi)), method="Powell",
                       options=dict(maxiter=6000))
        if best is None or res.fun < best.fun:
            best = res
    return best.x, best.fun


def _on_floor(m, q, quat=(1, 0, 0, 0)):
    """qpos with these joint angles, torso centred over the origin, lowest point 1 mm up."""
    d = mujoco.MjData(m)
    d.qpos[3:7] = quat
    d.qpos[7:] = q
    mujoco.mj_forward(m, d)
    z = np.concatenate([(d.geom_xpos[g] + p @ d.geom_xmat[g].reshape(3, 3).T)[:, 2]
                        for g, _, p in _mesh_points(m)])
    d.qpos[2] += 0.001 - z.min()
    d.qpos[:2] -= d.xipos[m.body("part_1").id][:2]
    return d.qpos.copy()


def main():
    src = open(SRC).read()
    home = re.search(r'<key name="home" qpos="([^"]*)"', src).group(1)
    xml = re.sub(r"\s*<keyframe>.*?</keyframe>", "", _with_ranges(src), flags=re.S)
    fmt = lambda q: " ".join(f"{v:.6g}" for v in q)

    def write(keys):
        body = "".join(f'    <key name="{k}" qpos="{v}" />\n' for k, v in keys.items())
        open(DST, "w").write(xml.replace("</mujoco>", f"  <keyframe>\n{body}  </keyframe>\n</mujoco>"))

    write({"home": home})
    # load through scene_morph.xml so the ring-closure contact excludes apply
    m = mujoco.MjModel.from_xml_path(SCENE)
    ring_q, rms = fit_ring(m)
    print(f"ring: {rms * 1000:.1f} mm rms per link from the wheel_robot shape")
    flat_q, height = fit_flat(m)
    print(f"flat: {height * 100:.1f} cm tall")
    stand_q, stand_cost = fit_stand(m)
    print(f"stand: fit cost {stand_cost:.3f}")
    write({"home": home,
           "ring": fmt(_on_floor(m, ring_q)),
           "flat": fmt(_on_floor(m, flat_q)),
           "stand": fmt(_on_floor(m, stand_q))})
    print("wrote", os.path.relpath(DST))


if __name__ == "__main__":
    main()
