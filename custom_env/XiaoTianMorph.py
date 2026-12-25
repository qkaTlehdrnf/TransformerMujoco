"""XiaoTian that changes form to get through different terrain.

The robot has three locomotion modes ("forms"):

    crawl  low, belly close to the ground: fits under low ceilings (tunnels)
    walk   legged, torso raised ~20 cm: climbs steps and rough ground
    roll   the two legs on each side close into a ring (the wheel_robot/ shape)
           and the whole robot rolls: cheapest and fastest on flat ground

Each episode builds a course along +x out of terrain segments (flat, rough, step,
tunnel) and puts a goal at its end. No single form is best everywhere, so the
robot has to change form along the way.

Two ways to use it (see morph_train.py for the hierarchy):

* Low level, `XiaoTianMorph-v0`: the commanded mode is part of the observation
  (one-hot). The reward pays for moving towards the goal *in the commanded form*,
  so the same policy learns each form's gait and, when the command changes, the
  transformation into the new form. Commands are random during training.
* High level, `XiaoTianMorphCourse-v0`: same env with mixed courses; a mode
  selector (MorphHighLevelEnv in morph_train.py) picks the command every
  `decision_steps` steps from the terrain scan and is paid for progress minus
  energy.

Actions are joint position offsets around the commanded form's posture
(keyframes flat / stand / ring), tracked by a PD controller under the 5 Nm motor
limit. When the command changes, that posture glides to the new form's
(~0.3 s at full speed). A 21st action sets how fast it glides (-1 = wait), so
the policy decides *when* to transform: e.g. roll the ring until the torso is
upright before opening into legs, otherwise it lands upside down. The policy
learns the gait on top with its offsets (push off, rock, shift weight). With
`residual=False` actions are absolute joint targets over the full range, and the
policy has to discover the forms itself (much harder: with a sparse form score it
never found the ring in 30k steps).
"""
import os

import mujoco
import numpy as np
from gym import utils
from gym.envs.mujoco import MujocoEnv
from gym.spaces import Box

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
XML = os.path.join(ASSETS, "scene_morph.xml")
# "real": convex-piece collisions, plastic friction, gear friction (tools/make_real_model.py)
MODELS = {"morph": XML, "real": os.path.join(ASSETS, "scene_real.xml"),
          "arena": os.path.join(ASSETS, "scene_arena.xml")}   # yard with obstacles (tools/make_arena.py)

MODES = ("crawl", "walk", "roll")
TERRAINS = ("flat", "rough", "step", "tunnel")

REST_HEIGHT = 0.093   # torso COM height in the resting pose
STAND_HEIGHT = 0.20   # torso COM height that counts as standing
CRAWL_TOP = 0.12      # robot's highest point must stay under this to count as crawling
# start pose (keyframe in mjmodel_morph.xml) for each form
FORM_KEYS = {"rest": "home", "crawl": "flat", "walk": "stand", "roll": "ring"}

def _layout(*parts):
    out, i = {}, 0
    for name, n in parts:
        out[name] = slice(i, i + n)
        i += n
    return out


# Terrain scan: points in a yaw-aligned grid around the torso (metres).
SCAN_X = np.linspace(-0.2, 0.6, 9)
SCAN_Y = np.linspace(-0.2, 0.2, 3)
SCAN_MAX_CLEARANCE = 0.5
OBS_INDEX = _layout(("body", 10), ("q", 20), ("qd", 20), ("last_action", 21),
                    ("posture", 20), ("goal", 3), ("mode", len(MODES)),
                    ("forms", len(MODES)), ("scan", 2 * SCAN_X.size * SCAN_Y.size))


class XiaoTianMorphEnv(MujocoEnv, utils.EzPickle):
    metadata = {"render_modes": ["human", "rgb_array", "depth_array"], "render_fps": 50}

    def __init__(
        self,
        terrains=TERRAINS,          # segment types to draw courses from
        segments=(1, 3),            # min, max number of non-flat segments per course
        course_length=3.0,
        mode=None,                  # fixed commanded mode, or None for random
        mode_switch_prob=0.004,     # per-step chance of a new random command (low level)
        start_forms=("rest", "crawl", "walk", "roll"),
        residual=True,
        action_scale=0.5,           # rad, size of the offsets around the form posture
        posture_tau=0.3,            # s, how fast the posture glides to a new form
        frame_skip=20,              # 1 ms physics, 50 Hz control
        kp=12.0, kd=0.4,
        progress_weight=2.0,
        form_weight=0.3,
        energy_weight=0.002,       # per watt; a 1 s transformation uses ~20 W, random flailing ~350 W
        smooth_weight=0.02,
        goal_bonus=20.0,
        progress_clip=0.5,          # m/s; progress above this earns nothing more
        energy_ref_speed=None,      # m/s; if set, energy is charged per metre (scaled by ref/speed)
        roll_pose=None,             # .npy with a full qpos replacing the ring as the roll form
        crawl_pose=None,            # .npy with 20 joint angles replacing the flat crawl posture
        cpg_state=None,             # .npz (qpos, qvel, t) on the gait's cycle: crawl episodes start there
        cpg_gait=None,              # .npy (q0, A, phase, f) of an open-loop gait: in crawl mode the
                                    # posture follows q0 + A sin(2 pi f t + phase), actions correct it
        progress_gate=1.0,          # 1: progress only pays while in the commanded form; 0: always
        servo_stall=5.0,            # N m, stall torque of every servo
        servo_wmax=None,            # rad/s, no-load speed: if set, torque falls linearly with speed
                                    # (DC-motor curve), so a joint cannot be strong and fast at once
        model="morph",              # "real": convex-piece collisions, plastic friction (see MODELS)
        tunnel_height=(0.13, 0.17),  # m, ceiling height range
        step_height=(0.03, 0.07),    # m
        **kwargs
    ):
        utils.EzPickle.__init__(self, terrains, segments, course_length, mode,
                                mode_switch_prob, start_forms, residual, action_scale,
                                posture_tau, frame_skip, kp, kd,
                                progress_weight, form_weight, energy_weight,
                                smooth_weight, goal_bonus, progress_clip, energy_ref_speed,
                                roll_pose, crawl_pose, cpg_state, cpg_gait, progress_gate, servo_stall, servo_wmax, model, tunnel_height, step_height, **kwargs)
        self._progress_clip = progress_clip
        self._energy_ref_speed = energy_ref_speed
        self._terrains = tuple(terrains)
        self._segments = segments
        self._course_length = course_length
        self._tunnel_height = tunnel_height
        self._step_height = step_height
        self._fixed_mode = mode
        self._mode_switch_prob = mode_switch_prob
        self._start_forms = start_forms
        self._residual = residual
        self._action_scale = action_scale
        self._posture_tau = posture_tau
        self._kp, self._kd = kp, kd
        self._stall, self._wmax = servo_stall, servo_wmax
        self._w = dict(progress=progress_weight, form=form_weight, energy=energy_weight,
                       smooth=smooth_weight, goal=goal_bonus)
        self.mode = 0
        self._prev_action = np.zeros(20)
        self.goal = np.array([course_length, 0.0])
        self.course = []

        obs_dim = OBS_INDEX["scan"].stop
        MujocoEnv.__init__(self, MODELS[model], frame_skip,
                           observation_space=Box(-np.inf, np.inf, (obs_dim,), np.float64),
                           **kwargs)
        m = self.model
        self.action_space = Box(-1.0, 1.0, (m.nu + (1 if residual else 0),), np.float32)
        self._jlo, self._jhi = m.jnt_range[1:].T.copy()
        # Actions are in joint (qpos) order; the motors are listed in another order
        # (joint_1..4, joint_11, ...), so map each motor to its joint.
        self._act_dof = np.array([m.jnt_dofadr[m.actuator_trnid[i, 0]] - 6 for i in range(m.nu)])
        self._key = {k: m.key_qpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, k)].copy()
                     for k in FORM_KEYS.values()}
        self._torso = m.body("part_1").id
        self._axle = np.array([1.0, 0.0, 0.0])   # rolling axis in the torso frame
        if roll_pose:   # e.g. the 4-spoke wheel: legs straight out in one plane
            self._key["ring"] = np.load(roll_pose)
            self.data.qpos[:] = self._key["ring"]
            mujoco.mj_kinematics(m, self.data)
            # the pose is saved standing up with its axle along world y
            self._axle = self.data.xmat[self._torso].reshape(3, 3).T @ np.array([0.0, 1.0, 0.0])
        self._progress_gate = progress_gate
        self._cpg = np.load(cpg_gait) if cpg_gait else None
        self._cpg_state = dict(np.load(cpg_state)) if cpg_state else None
        self._t = 0.0
        if crawl_pose:   # e.g. the low scuttle posture found by the open-loop gait search
            self._key["flat"] = self._key["flat"].copy()
            self._key["flat"][7:] = np.clip(np.load(crawl_pose)[:20], self._jlo, self._jhi)
        self._ring_q = self._key["ring"][7:]
        self._form_q = np.array([self._key[FORM_KEYS[f]][7:] for f in MODES])
        self._posture = self._key["home"][7:].copy()
        self._obs_ids = [m.geom(f"obs{i}").id for i in range(32)]
        self._ceil_ids = [m.geom(f"ceil{i}").id for i in range(6)]
        self._torso = m.body("part_1").id
        # a few hundred mesh vertices per link, to measure the robot's height cheaply
        self._mesh_pts = []
        for g in range(m.ngeom):
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[g] == 0:
                a, n = m.mesh_vertadr[m.geom_dataid[g]], m.mesh_vertnum[m.geom_dataid[g]]
                self._mesh_pts.append((g, m.mesh_vert[a:a + n][:: max(1, n // 200)].copy()))

    # ------------------------------------------------------------------ control
    def _target(self, action):
        action = np.clip(action[:20], -1, 1)
        if self._residual:
            return np.clip(self._posture + self._action_scale * action, self._jlo, self._jhi)
        return self._jlo + (action + 1) * 0.5 * (self._jhi - self._jlo)

    def do_simulation(self, action, n_frames):
        target = self._target(action)
        self._power = 0.0
        for _ in range(n_frames):
            q, qd = self.data.qpos[7:], self.data.qvel[6:]
            tau = self._kp * (target - q) - self._kd * qd
            if self._wmax:
                w = qd / self._wmax  # driving with the motion loses torque, braking keeps it
                tau = np.clip(tau, self._stall * np.clip(-1 - w, -1, 0), self._stall * np.clip(1 - w, 0, 1))
            else:
                tau = np.clip(tau, -self._stall, self._stall)
            self.data.ctrl[:] = tau[self._act_dof]
            mujoco.mj_step(self.model, self.data)
            self._power += np.abs(tau * self.data.qvel[6:]).sum()
        self._power /= n_frames  # mean mechanical power (W)

    # ------------------------------------------------------------ measurements
    @property
    def torso_pos(self):
        return self.data.xipos[self._torso]

    @property
    def upright(self):
        return float(self.data.xmat[self._torso][8])

    def _yaw_frame(self):
        r = self.data.xmat[self._torso].reshape(3, 3)
        fwd = r[:2, 0] / (np.linalg.norm(r[:2, 0]) + 1e-9)
        return np.array([[fwd[0], -fwd[1]], [fwd[1], fwd[0]]])  # columns: forward, left

    def robot_top(self):
        d = self.data
        return max((d.geom_xpos[g] + p @ d.geom_xmat[g].reshape(3, 3).T)[:, 2].max()
                   for g, p in self._mesh_pts)

    def ground_height(self, xy):
        """Height of the ground (floor + obstacles, not ceilings) under a point."""
        pnt = np.array([xy[0], xy[1], 1.0])
        gid = np.array([-1], np.int32)
        dist = mujoco.mj_ray(self.model, self.data, pnt, np.array([0, 0, -1.0]),
                             np.array([0, 0, 1, 0, 0, 0], np.uint8), 1, -1, gid)
        return 1.0 - dist if dist >= 0 else 0.0

    def clearance(self, xy, ground):
        pnt = np.array([xy[0], xy[1], ground + 0.002])
        gid = np.array([-1], np.int32)
        dist = mujoco.mj_ray(self.model, self.data, pnt, np.array([0, 0, 1.0]),
                             np.array([0, 1, 0, 0, 0, 0], np.uint8), 1, -1, gid)
        return SCAN_MAX_CLEARANCE if dist < 0 else min(dist, SCAN_MAX_CLEARANCE)

    def terrain_scan(self):
        rot, c = self._yaw_frame(), self.torso_pos
        hs, cs = [], []
        for x in SCAN_X:
            for y in SCAN_Y:
                xy = c[:2] + rot @ np.array([x, y])
                g = self.ground_height(xy)
                hs.append(g - c[2])
                cs.append(self.clearance(xy, g))
        return np.array(hs), np.array(cs)

    def form_scores(self):
        """How much the current body shape looks like each mode, each in [0, 1]."""
        ground = self.ground_height(self.torso_pos[:2])
        height = self.torso_pos[2] - ground
        top = self.robot_top() - ground
        up = max(self.upright, 0.0)
        # 1 under CRAWL_TOP, fading to 0 at 27 cm (standing / ring height)
        crawl = np.clip((0.27 - top) / (0.27 - CRAWL_TOP), 0, 1) ** 2 * abs(self.upright)
        walk = np.clip((height - REST_HEIGHT) / (STAND_HEIGHT - REST_HEIGHT), 0, 1) * up
        diff = np.angle(np.exp(1j * (self.data.qpos[7:] - self._ring_q)))
        # ring shape (lenient, so rocking and pushing off still count) times how
        # well the ring stands on its rim: the axle is the torso's x axis and must
        # stay level, a ring lying on its side scores 0
        axle_z = abs(float((self.data.xmat[self._torso].reshape(3, 3) @ self._axle)[2]))
        roll = float(np.exp(-np.mean(diff ** 2) / 0.3)) * (1.0 - axle_z)
        walk *= 1.0 - roll   # a ring also lifts the torso, but it is not standing
        return np.array([crawl, walk, roll])

    # ------------------------------------------------------------------ course
    def _build_course(self):
        m, rng = self.model, self.np_random
        for g in self._obs_ids + self._ceil_ids:
            m.body_pos[m.geom_bodyid[g]] = (0, 0, -5)
        types = ["flat"]
        n = rng.integers(self._segments[0], self._segments[1] + 1)
        hard = [t for t in self._terrains if t != "flat"]
        if hard:
            types += list(rng.choice(hard, size=n))
        if len(types) == 1 or "flat" in self._terrains and rng.uniform() < 0.3:
            types.append("flat")
        seg_len = (self._course_length - 0.4) / max(1, len(types) - 1)
        x, obs, ceil = 0.4, iter(self._obs_ids), iter(self._ceil_ids)
        self.course = [("flat", -1.0, 0.4)]
        for t in types[1:]:
            if t == "rough":
                for _ in range(8):
                    sx, sy = rng.uniform(0.03, 0.08, 2)
                    h = rng.uniform(0.01, 0.03)
                    self._place(next(obs), (x + rng.uniform(0, seg_len), rng.uniform(-0.4, 0.4), h / 2),
                                (sx, sy, h / 2))
            elif t == "step":
                h = rng.uniform(*self._step_height)
                self._place(next(obs), (x + seg_len * 0.6, 0, h / 2), (seg_len * 0.4, 1.5, h / 2))
            elif t == "tunnel":
                h = rng.uniform(*self._tunnel_height)   # flat form is 7.7 cm, ring 28 cm
                self._place(next(ceil), (x + seg_len / 2, 0, h + 0.01), (seg_len / 2, 1.5, 0.01))
            self.course.append((t, x, x + seg_len))
            x += seg_len
        self.goal = np.array([self._course_length, 0.0])

    def _place(self, g, pos, half):
        """Move and resize a terrain box. The box's body is moved (not the geom),
        and its bounding volume is updated, otherwise MuJoCo's midphase keeps
        culling collisions against the compile-time size."""
        m = self.model
        b = m.geom_bodyid[g]
        m.body_pos[b] = pos
        m.geom_pos[g] = 0
        m.geom_size[g] = half
        m.geom_rbound[g] = np.linalg.norm(half)
        m.geom_aabb[g] = (0, 0, 0, *half)
        m.bvh_aabb[m.body_bvhadr[b]] = (0, 0, 0, *half)

    def terrain_at(self, x):
        for t, a, b in self.course:
            if a <= x < b:
                return t
        return "flat"

    # ------------------------------------------------------------- gym api
    def set_mode(self, mode):
        self.mode = int(mode)

    def reset_model(self):
        self._build_course()
        rng = self.np_random
        form = rng.choice(self._start_forms)
        qpos = self._key[FORM_KEYS[form]].copy()
        qpos[7:] += rng.uniform(-0.05, 0.05, 20)
        qpos[7:] = np.clip(qpos[7:], self._jlo, self._jhi)
        # random heading, torso placed at the course start
        yaw = rng.uniform(-np.pi, np.pi)
        quat = np.empty(4)
        mujoco.mju_mulQuat(quat, np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]), qpos[3:7])
        qpos[3:7] = quat
        self.set_state(qpos, np.zeros(self.model.nv))
        qpos[:2] -= self.torso_pos[:2]
        self.set_state(qpos, np.zeros(self.model.nv))
        self.mode = MODES.index(self._fixed_mode) if self._fixed_mode else int(rng.integers(len(MODES)))
        if self._cpg_state is not None and MODES[self.mode] == "crawl":
            # start on the open-loop gait's cycle, turned to a random heading
            c = self._cpg_state
            qpos, qvel = c["qpos"].copy(), c["qvel"].copy()
            rot = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
            mujoco.mju_mulQuat(quat, rot, qpos[3:7]); qpos[3:7] = quat
            R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
            qvel[:3] = R @ qvel[:3]   # free joint: world-frame linear velocity (angular is local)
            self.set_state(qpos, qvel)
            qpos[:2] -= self.torso_pos[:2]
            self.set_state(qpos, qvel)
            self._t = float(c["t"])
            self._posture = qpos[7:].copy()
            self._prev_action = np.zeros(21)
            self._dist = self._goal_dist()
            return self._get_obs()
        self._t = 0.0
        # hold the start pose for a moment so the robot settles on the ground
        self._posture = qpos[7:].copy()
        self._prev_action = (np.zeros(21) if self._residual
                             else 2 * (qpos[7:] - self._jlo) / (self._jhi - self._jlo) - 1)
        self.do_simulation(self._prev_action, 200)
        self._dist = self._goal_dist()
        return self._get_obs()

    def _goal_dist(self):
        return float(np.linalg.norm(self.goal - self.torso_pos[:2]))

    def step(self, action):
        action = np.clip(action, -1, 1)
        self._t += self.dt
        if self._cpg is not None and MODES[self.mode] == "crawl":   # follow the open-loop gait
            g = self._cpg
            self._posture = np.clip(g[:20] + np.clip(g[20:40], 0, 1.2)
                                    * np.sin(2 * np.pi * np.clip(g[60], 0.3, 3.0) * self._t + g[40:60]),
                                    self._jlo, self._jhi)
        elif self._residual:   # glide the posture towards the commanded form's
            rate = (action[20] + 1) / 2 * min(1.0, self.dt / self._posture_tau)
            self._posture += (self._form_q[self.mode] - self._posture) * rate
        self.do_simulation(action, self.frame_skip)
        if self._fixed_mode is None and self.np_random.uniform() < self._mode_switch_prob:
            self.mode = int(self.np_random.integers(len(MODES)))

        dist = self._goal_dist()
        progress = (self._dist - dist) / self.dt   # m/s towards the goal
        self._dist = dist
        forms = self.form_scores()
        in_form = forms[self.mode]
        w = self._w
        c = self._progress_clip
        gate = 1.0 - self._progress_gate * (1.0 - in_form)
        r_progress = w["progress"] * np.clip(progress, -c, c) * gate
        r_form = w["form"] * in_form
        r_energy = -w["energy"] * self._power
        if self._energy_ref_speed:   # cost per metre: cheaper per step when moving faster
            r_energy *= np.clip(self._energy_ref_speed / max(progress, 1e-6), 0.25, 2.0)
        r_smooth = -w["smooth"] * np.mean((action - self._prev_action) ** 2)
        reached = dist < 0.15
        reward = r_progress + r_form + r_energy + r_smooth + (w["goal"] if reached else 0.0)
        self._prev_action = action.copy()

        x = self.torso_pos[0]
        info = dict(progress=progress, power=self._power, forms=forms, mode=self.mode,
                    in_form=in_form, terrain=self.terrain_at(x), x=x, reached=reached,
                    r_progress=r_progress, r_form=r_form, r_energy=r_energy)
        if self.render_mode == "human":
            self.render()
        return self._get_obs(), reward, bool(reached), False, info

    def _get_obs(self):
        d = self.data
        r = d.xmat[self._torso].reshape(3, 3)
        gravity = r.T @ np.array([0, 0, -1.0])
        # velocities scaled and clipped: a spinning ring or flailing legs otherwise
        # feed values of 10-50 into the networks, and the critics diverged
        lin = np.clip(r.T @ d.qvel[:3], -3, 3)
        ang = np.clip(d.qvel[3:6] / 5.0, -3, 3)
        q = 2 * (d.qpos[7:] - self._jlo) / (self._jhi - self._jlo) - 1
        qd = np.clip(d.qvel[6:] / 10.0, -3, 3)
        to_goal = self.goal - self.torso_pos[:2]
        goal_local = self._yaw_frame().T @ to_goal
        goal = np.array([*goal_local / (np.linalg.norm(goal_local) + 1e-9),
                         min(np.linalg.norm(to_goal), 3.0)])
        heights, clear = self.terrain_scan()
        mode = np.eye(len(MODES))[self.mode]
        posture = 2 * (self._posture - self._jlo) / (self._jhi - self._jlo) - 1
        return np.concatenate([gravity, lin, ang, [self.torso_pos[2]], q, qd,
                               self._prev_action, posture, goal, mode, self.form_scores(),
                               heights, clear])

    def viewer_setup(self):
        assert self.viewer is not None
        self.viewer.cam.distance = 1.5
