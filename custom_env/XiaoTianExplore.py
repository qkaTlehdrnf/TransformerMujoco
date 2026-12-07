"""XiaoTian environment for self-driven learning ("newborn foal").

Differences from XiaoTianEnv:
- The episode never ends because the robot fell. Like a foal, it can fall and
  get up again; episodes only end by time limit.
- Half of the episodes start from a random fallen pose (random orientation and
  joint angles, dropped onto the floor), the rest from the resting home pose.
- The environment reward is only a small task signal (`goal`):
    "stand": righting term (0..0.3, how upright the torso is, even lying down)
             + how far the torso has risen from resting height (9 cm) towards
             20 cm, times how upright it is (0..1 per step);
    "walk":  standing score times forward speed;
    "none":  no task reward, pure curiosity.
  The novelty (autoencoder) bonus is added by the learner, see curiosity.py.
- Control cost is much smaller, so trying movements is cheap.

The previous forward-velocity + survival reward is still XiaoTian-v0.
"""
import numpy as np
import mujoco

from custom_env.XiaoTian import XiaoTianEnv

REST_HEIGHT = 0.093   # torso COM height in the home (resting) pose
STAND_HEIGHT = 0.20   # target torso COM height. The export pose (~0.30 m) has the
                      # legs too close together to balance, so aim for a wide stance.


class XiaoTianExploreEnv(XiaoTianEnv):
    def __init__(
        self,
        goal="stand",
        fallen_start_prob=0.5,
        settle_seconds=0.5,
        walk_target_speed=0.3,
        righting_weight=0.3,
        ctrl_cost_weight=0.02,
        **kwargs
    ):
        assert goal in ("stand", "walk", "none"), goal
        self._goal = goal
        self._fallen_start_prob = fallen_start_prob
        self._settle_seconds = settle_seconds
        self._walk_target_speed = walk_target_speed
        self._righting_weight = righting_weight
        super().__init__(
            ctrl_cost_weight=ctrl_cost_weight,
            terminate_when_unhealthy=False,
            **kwargs
        )

    # --- measurements -------------------------------------------------------
    @property
    def torso_height(self):
        return float(self.data.body("part_1").xipos[2])

    @property
    def upright(self):
        # z component of the torso's up axis: 1 upright, 0 on its side, -1 upside down
        return float(self.data.body("part_1").xmat[8])

    def stand_score(self):
        rise = (self.torso_height - REST_HEIGHT) / (STAND_HEIGHT - REST_HEIGHT)
        return float(np.clip(rise, 0.0, 1.0) * max(self.upright, 0.0))

    # --- step / reset -------------------------------------------------------
    def step(self, action):
        xy_before = self.data.body("part_1").xipos[:2].copy()
        self.do_simulation(action, self.frame_skip)
        xy_after = self.data.body("part_1").xipos[:2].copy()
        x_velocity, y_velocity = (xy_after - xy_before) / self.dt

        stand = self.stand_score()
        # Righting term: rewards turning the torso upright even while lying down,
        # so a robot on its back or side still has a direction to improve in.
        righting = self._righting_weight * (self.upright + 1.0) / 2.0
        if self._goal == "stand":
            goal_reward = righting + stand
        elif self._goal == "walk":
            goal_reward = righting + stand * np.clip(x_velocity / self._walk_target_speed, -1, 1)
        else:
            goal_reward = 0.0

        ctrl_cost = self.control_cost(action)
        reward = goal_reward - ctrl_cost
        observation = self._get_obs()
        info = {
            "goal_reward": goal_reward,
            "stand_score": stand,
            "righting_reward": righting,
            "standing": stand > 0.8,
            "torso_height": self.torso_height,
            "upright": self.upright,
            "reward_ctrl": -ctrl_cost,
            "x_velocity": x_velocity,
            "y_velocity": y_velocity,
            "x_position": xy_after[0],
            "y_position": xy_after[1],
        }
        if self.render_mode == "human":
            self.render()
        return observation, reward, False, False, info

    def reset_model(self):
        if self.np_random.uniform() >= self._fallen_start_prob:
            return super().reset_model()

        # Random fallen start: random orientation and joint angles, dropped from
        # just above the floor, then left to settle with zero torque.
        qpos = self.init_qpos.copy()
        quat = self.np_random.standard_normal(4)
        qpos[3:7] = quat / np.linalg.norm(quat)
        limited = self.model.jnt_limited[1:].astype(bool)
        lo, hi = self.model.jnt_range[1:].T
        qpos[7:][limited] = self.np_random.uniform(lo[limited], hi[limited])
        qpos[:3] = 0.0
        self.set_state(qpos, np.zeros(self.model.nv))
        # Lift so the lowest point of the robot is 2 cm above the floor.
        lowest = self._lowest_point()
        qpos[2] += 0.02 - lowest
        self.set_state(qpos, np.zeros(self.model.nv))

        self.data.ctrl[:] = 0.0
        for _ in range(int(self._settle_seconds / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)
        return self._get_obs()

    def _lowest_point(self):
        m, d = self.model, self.data
        lowest = np.inf
        for g in range(m.ngeom):
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mid = m.geom_dataid[g]
            a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            verts = d.geom_xpos[g] + m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T
            lowest = min(lowest, verts[:, 2].min())
        return lowest
