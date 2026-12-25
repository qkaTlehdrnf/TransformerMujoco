"""XiaoTian with a camera: walk through a yard of random obstacles to a glowing goal.

The body is driven by a walking policy trained in XiaoTianFoalEnv on bare flat
ground. It takes a direction (`command`) and knows nothing about obstacles. What
the robot knows about them comes from the camera on its head:

    see()   -> RGB image, depth image (metres, with stereo-camera-like noise) and
               the camera pose as the robot itself believes it to be (odometry
               drifts a little, as leg odometry + IMU would)

Every reset draws a new map: which obstacles, where, at what angle, where the robot
starts, which way it faces and where the goal is. Maps on which a straight walk
would already work, or that have no way through, are redrawn.
`true_shortest()` uses the real map and is only for scoring.
"""
import mujoco
import numpy as np
from scipy.spatial import cKDTree
from skimage.graph import MCP_Geometric

from custom_env.XiaoTianFoal import XiaoTianFoalEnv

HALF = 5.0            # m, half side of the arena
CAM_YAW = np.radians(120.0)   # body direction the walking policy travels along = camera direction
ROBOT_RADIUS = 0.36   # m, legs included, while walking
GOAL_RADIUS = 0.35    # m, torso this close to the beacon = arrived
CAM_W, CAM_H, CAM_FOVY = 160, 100, 58.0
MAX_DEPTH = 6.0       # m, farther readings are dropped
CELL = 0.05           # m, grid used for scoring


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class XiaoTianVisionEnv(XiaoTianFoalEnv):
    def __init__(self, n_obstacles=(14, 20), goal_dist=(6.0, 8.5), depth_noise=0.008,
                 odom_scale=0.02, odom_yaw=0.004, **kwargs):
        self._n_obstacles, self._goal_range = n_obstacles, goal_dist
        self._depth_noise, self._odom_scale, self._odom_yaw = depth_noise, odom_scale, odom_yaw
        self._cam_renderer = None
        self.obstacles, self.goal_xy, self.start_xy = [], np.zeros(2), np.zeros(2)
        kwargs.setdefault("w_walk", 10.0)
        kwargs.setdefault("stand_start", 1.0)
        super().__init__(model="arena", **kwargs)
        m = self.model
        m.vis.global_.offwidth, m.vis.global_.offheight = 1920, 1080   # gym shrinks these
        a, n = m.text_adr[0], m.text_size[0]
        spec = m.text_data[a:a + n - 1] if isinstance(m.text_data, bytes) else bytes(m.text_data[a:a + n - 1])
        self._foot = []
        for s in spec.decode().rstrip("\0").split():
            kind, shape, dims = s.split(":")
            self._foot.append((kind, shape, [float(v) for v in dims.split(",")]))
        self._blocks = [m.body(f"block{i}").id for i in range(len(self._foot))]
        self._goal_mocap = m.body_mocapid[m.body("goal").id]
        self._floor = m.geom("floor").id
        self._cam_id = m.camera("eye").id

    # ------------------------------------------------------------------- map
    @staticmethod
    def _footprint_dist(fp, pose, pts):
        """Distance from points to an obstacle's outline (0 inside)."""
        x, y, yaw = pose
        d = pts - [x, y]
        if fp[1] == "disc":
            return np.maximum(np.linalg.norm(d, axis=-1) - fp[2][0], 0)
        c, s = np.cos(yaw), np.sin(yaw)
        local = np.stack([d[..., 0] * c + d[..., 1] * s, -d[..., 0] * s + d[..., 1] * c], -1)
        return np.linalg.norm(np.maximum(np.abs(local) - fp[2], 0), axis=-1)

    def clearance_at(self, pts):
        """True distance from points to the nearest obstacle or wall."""
        pts = np.asarray(pts, float)
        out = np.min(HALF - np.abs(pts), axis=-1)
        for i, pose in self.obstacles:
            out = np.minimum(out, self._footprint_dist(self._foot[i], pose, pts))
        return out

    def true_shortest(self, radius=ROBOT_RADIUS):
        """Length of the shortest collision-free path on the real map (inf if none)."""
        ax = np.arange(-HALF, HALF, CELL) + CELL / 2
        grid = np.stack(np.meshgrid(ax, ax, indexing="ij"), -1)
        cost = np.where(self.clearance_at(grid) > radius, 1.0, -1.0)
        ij = lambda p: tuple(np.clip(((np.asarray(p) + HALF) / CELL).astype(int), 0, len(ax) - 1))
        if cost[ij(self.start_xy)] < 0 or cost[ij(self.goal_xy)] < 0:
            return np.inf, None
        mcp = MCP_Geometric(cost)
        cum, _ = mcp.find_costs([ij(self.start_xy)], [ij(self.goal_xy)])
        if not np.isfinite(cum[ij(self.goal_xy)]):
            return np.inf, None
        path = pts = -HALF + CELL * (np.array(mcp.traceback(ij(self.goal_xy))) + 0.5)
        # pull the 8-connected path taut, so its length is a real shortest path
        keep, i = [0], 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1:
                seg = np.linspace(pts[i], pts[j], max(2, int(np.linalg.norm(pts[j] - pts[i]) / 0.03)))
                if (self.clearance_at(seg) > radius - 0.02).all():
                    break
                j -= 1
            keep.append(j); i = j
        path = pts[keep]
        return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()), path

    def _draw_map(self, rng):
        lim = HALF - 0.7
        for _ in range(500):
            a = rng.uniform(-np.pi, np.pi)
            s, g = rng.uniform(-lim, lim, 2), rng.uniform(-lim, lim, 2)
            if not self._goal_range[0] <= np.linalg.norm(s - g) <= self._goal_range[1]:
                continue
            n = int(rng.integers(self._n_obstacles[0], self._n_obstacles[1] + 1))
            ids = rng.permutation(len(self._foot))[:n]
            self.obstacles, self.start_xy, self.goal_xy = [], s, g
            for i in ids:
                fp = self._foot[i]
                r = np.linalg.norm(fp[2]) if fp[1] == "box" else fp[2][0]
                for _ in range(30):
                    # half of them gather around the straight line, where they matter
                    p = (s + (g - s) * rng.uniform(.15, .85) + rng.normal(0, .9, 2) if rng.uniform() < .5
                         else rng.uniform(-HALF + .3, HALF - .3, 2))
                    pose = (p[0], p[1], rng.uniform(-np.pi, np.pi))
                    if np.abs(p).max() > HALF - r - .05:
                        continue
                    if (self._footprint_dist(fp, pose, s) < 0.95 or self._footprint_dist(fp, pose, g) < 0.65
                            or any(np.linalg.norm(p - q[:2]) < r + (np.linalg.norm(self._foot[j][2])) + 0.08
                                   for j, q in self.obstacles)):
                        continue
                    self.obstacles.append((int(i), pose))
                    break
            line = np.linspace(s, g, 200)
            if self.clearance_at(line).min() > 0.15:   # straight ahead must be blocked
                continue
            self.shortest, self.shortest_path = self.true_shortest(ROBOT_RADIUS + 0.06)
            if np.isfinite(self.shortest):
                return
        raise RuntimeError("no solvable map found")

    def reset_model(self):
        super().reset_model()   # standing start at the origin, random heading
        m, d, rng = self.model, self.data, self.np_random
        self._draw_map(rng)
        for b in self._blocks:
            m.body_pos[b] = (0, 0, -20)
        for i, (x, y, yaw) in self.obstacles:
            m.body_pos[self._blocks[i]] = (x, y, 0)
            m.body_quat[self._blocks[i]] = (np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
        d.mocap_pos[self._goal_mocap] = (*self.goal_xy, 0)
        qpos = d.qpos.copy()
        qpos[:2] += self.start_xy - self.torso_pos[:2]
        self.set_state(qpos, d.qvel * 0)
        self._sensor_rng = np.random.default_rng(int(rng.integers(2 ** 31)))
        self._last_true = self.torso_pos[:2].copy()
        self._odo_xy = self.torso_pos[:2].copy()
        self._odo_yaw_err = 0.0
        self._odo_gain = 1 + self._sensor_rng.normal(0, self._odom_scale)
        self.command(self.heading)
        self.hits, self._touching = 0, False
        return self._get_obs()

    # --------------------------------------------------------------- driving
    @property
    def heading(self):
        """True direction the camera (= walking direction) points, world frame."""
        f = self._yaw_frame()[:, 0]
        return float(wrap(np.arctan2(f[1], f[0]) + CAM_YAW))

    def command(self, direction):
        """Walk towards this true world direction."""
        self.goal = self.torso_pos[:2] + 20.0 * np.array([np.cos(direction), np.sin(direction)])
        self._dist = self._goal_dist()

    def stand_action(self, blend=1.0):
        """Action that moves the joints from where they are to the standing pose."""
        q = self.data.qpos[7:] * (1 - blend) + self._stand_q * blend
        return np.append(np.clip((q - self._posture) / self._action_scale, -1, 1), 0.0)

    def believed_pose(self):
        """x, y, heading from drifting odometry."""
        return self._odo_xy[0], self._odo_xy[1], wrap(self.heading + self._odo_yaw_err)

    def step(self, action):
        obs, r, _, _, info = super().step(action)
        move = self.torso_pos[:2] - self._last_true
        self._last_true = self.torso_pos[:2].copy()
        self._odo_yaw_err += self._sensor_rng.normal(0, self._odom_yaw * np.sqrt(self.dt))
        c, s = np.cos(self._odo_yaw_err), np.sin(self._odo_yaw_err)
        self._odo_xy = self._odo_xy + self._odo_gain * np.array([[c, -s], [s, c]]) @ move
        touching = self._touches_obstacle()
        self.hits += touching and not self._touching
        self._touching = touching
        dist = float(np.linalg.norm(self.goal_xy - self.torso_pos[:2]))
        info.update(goal_dist=dist, arrived=dist < GOAL_RADIUS, touching=touching, hits=self.hits)
        return obs, r, dist < GOAL_RADIUS, False, info

    def _touches_obstacle(self):
        m, d = self.model, self.data
        for g, dist in zip(d.contact.geom, d.contact.dist):
            body = m.geom_bodyid[g]
            robot = (body >= 1) & (body <= 21)
            # one side is the robot, the other neither the robot nor the floor
            if dist < 0 and robot.any() and not robot.all() and self._floor not in g:
                return True
        return False

    # ---------------------------------------------------------------- seeing
    def see(self):
        if self._cam_renderer is None:
            self._cam_renderer = mujoco.Renderer(self.model, CAM_H, CAM_W)
            self._cam_opt = mujoco.MjvOption()
            self._cam_opt.geomgroup[:] = [1, 0, 1, 0, 1, 0]
        r, d = self._cam_renderer, self.data
        r.update_scene(d, camera=self._cam_id, scene_option=self._cam_opt)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        rgb = r.render().copy()
        r.enable_depth_rendering()
        depth = r.render().copy()
        r.disable_depth_rendering()
        far = depth > MAX_DEPTH
        depth += self._sensor_rng.normal(0, 1, depth.shape) * self._depth_noise * np.minimum(depth, MAX_DEPTH) ** 2
        depth[far] = np.inf
        # camera pose as believed: tilt from the IMU, position and heading from odometry
        c, s = np.cos(self._odo_yaw_err), np.sin(self._odo_yaw_err)
        rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        rot = rz @ d.cam_xmat[self._cam_id].reshape(3, 3)
        off = rz @ (d.cam_xpos[self._cam_id] - [*self.torso_pos[:2], 0])
        return dict(rgb=rgb, depth=depth, own=self._own_pixels(depth), pos=off + [*self._odo_xy, 0], rot=rot)

    def _own_pixels(self, depth):
        """Pixels that show the robot's own legs, from its joint angles."""
        d = self.data
        own = np.zeros(depth.shape, bool)
        near = depth < 0.6
        if near.any():
            pts = np.concatenate([d.geom_xpos[g] + p @ d.geom_xmat[g].reshape(3, 3).T for g, p in self._mesh_pts])
            f = 0.5 * CAM_H / np.tan(np.radians(CAM_FOVY) / 2)
            v, u = np.nonzero(near)
            z = depth[near]
            ray = np.stack([(u + .5 - CAM_W / 2) / f * z, -(v + .5 - CAM_H / 2) / f * z, -z], -1)
            seen = ray @ d.cam_xmat[self._cam_id].reshape(3, 3).T + d.cam_xpos[self._cam_id]
            own[near] = cKDTree(pts).query(seen, distance_upper_bound=0.04)[0] < 0.04
        return own
