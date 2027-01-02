"""Discrete movement skills discovered by reinforcement learning alone.

No target postures, no keyframes, no hint of which way up is right. The robot
starts limp on the floor (the foal reset: random joints, often on its side or
back), and the observation carries a skill number z (one-hot, n_skills of them).
z is drawn at random at the start and redrawn every switch_steps (3-5 s), so
the policy also learns to change from one skill into another.

What makes the skills different is not written here but in skills.py: a
discriminator tries to tell z from the torso's state (gravity direction in the
body frame, velocities, height; see SKILL_FEATURES), and the policy is
paid log q(z | state) + log n_skills, i.e. for being in a state that shows
which skill it is doing (DIAYN, Eysenbach et al. 2018). Skills therefore spread
out into body shapes and motions that are easy to tell apart, such as low and
flat, up on legs, curled and rolling, and they stay discrete because z is.

The env reward is only
    w_move * planar speed (any direction, clipped at move_clip m/s)
    - energy (per watt) - jerk (change of action),
so with w_move > 0 every skill is pushed to travel, and the discriminator pushes
them to travel in different ways. w_move = 0 gives pure skill discovery.

archive_start > 0 (Go-Explore style, Ecoffet et al. 2021): the env keeps an archive
of states it has visited, one per cell of (torso height in 2 cm bins, up-axis in
0.25 bins), and that share of episodes starts from an archived state instead of a
limp fall, preferring rarely visited cells. A skill that once got the torso to
12 cm then gets to practise from there instead of from the floor every time. The
archive only decides where episodes start; it pays nothing and names no target.

w_height_novelty > 0 adds a count-based novelty bonus on the torso height alone:
w / sqrt(visits of its 1 cm bin). Heights the robot has rarely held pay more, so
exploration is pushed towards unfamiliar heights, but no height, pose or form is
preferred once it is familiar.

Actions are the foal env's: joint targets as offsets (+-1.5 rad) around the
resting posture, which covers nearly the whole joint range.
"""
import numpy as np

from custom_env.XiaoTianFoal import XiaoTianFoalEnv
from custom_env.XiaoTianMorph import OBS_INDEX

# slice of the observation the discriminator sees: the torso's gravity direction, linear and
# angular velocity and height. Not the 20 joint angles: with them it memorises every single
# trajectory (100% on seen episodes, chance on new ones) and then pays every motion alike.
# From the torso alone a skill can only be told by how the body is carried and moves
# (low / high, belly down / on its side, still / travelling / spinning).
SKILL_FEATURES = (0, OBS_INDEX["body"].stop)
# skill_feat="pose": the discriminator sees only gravity in the body frame and torso height,
# so skills can only be told apart by how the body is held, not by how fast it moves or spins
POSE_FEATURES = [0, 1, 2, OBS_INDEX["body"].stop - 1]


class XiaoTianSkillEnv(XiaoTianFoalEnv):
    def __init__(self, n_skills=4, w_move=5.0, move_clip=0.8, switch_steps=(150, 250),
                 fixed_skill=None, archive_start=0.0, w_height_novelty=0.0, skill_feat="body",
                 **kwargs):
        self.skill_features = POSE_FEATURES if skill_feat == "pose" else SKILL_FEATURES
        self.n_skills, self._w_move, self._move_clip = int(n_skills), w_move, move_clip
        self._switch, self._fixed = switch_steps, fixed_skill
        self.skill, self._countdown = 0, 0
        self._archive_start = archive_start
        self.archive = {}   # cell -> [qpos, qvel, visits]
        self._w_hnov, self._hcount = w_height_novelty, {}
        super().__init__(**kwargs)
        from gym.spaces import Box
        dim = self.observation_space.shape[0] + self.n_skills
        self.observation_space = Box(-np.inf, np.inf, (dim,), np.float64)

    def _new_skill(self):
        rng = self.np_random
        if self._fixed is not None:
            self.skill = int(self._fixed)
        else:
            self.skill = int(rng.integers(self.n_skills))
        self._countdown = int(rng.integers(self._switch[0], self._switch[1] + 1))

    def set_skill(self, z, hold=10 ** 9):
        self.skill, self._countdown = int(z), hold

    def _get_obs(self):
        obs = super()._get_obs()
        return np.concatenate([obs, np.eye(self.n_skills)[self.skill]])

    def _cell(self):
        return (int(self.torso_pos[2] / 0.02), int((self.upright + 1) / 0.25))

    def _record(self):
        c = self._cell()
        e = self.archive.get(c)
        if e is None:
            self.archive[c] = [self.data.qpos.copy(), self.data.qvel.copy(), 1]
        else:
            e[2] += 1
            if self.np_random.uniform() < 1.0 / e[2]:   # keep a uniform sample of the cell
                e[0], e[1] = self.data.qpos.copy(), self.data.qvel.copy()

    def reset_model(self):
        self._new_skill()
        rng = self.np_random
        if self.archive and rng.uniform() < self._archive_start:
            cells = list(self.archive)
            w = np.array([1.0 / np.sqrt(self.archive[c][2]) for c in cells])
            qpos, qvel, _ = self.archive[cells[rng.choice(len(cells), p=w / w.sum())]]
            qpos = qpos.copy()
            XiaoTianFoalEnv.__mro__[1].reset_model(self)   # fresh course / goal bookkeeping
            self.set_state(qpos, qvel.copy())
            qpos[:2] -= self.torso_pos[:2]
            self.set_state(qpos, qvel.copy())
            self._posture = self._key["home"][7:].copy()
            self._prev_action = np.zeros(21)
            self._dist = self._goal_dist()
            self.stood_steps = 0
            return self._get_obs()
        return super().reset_model()

    def step(self, action):
        before = self.torso_pos[:2].copy()
        obs, r_foal, _, _, info = super().step(action)
        # speed of the torso's centre of mass: the free joint's origin lies far outside the
        # body, so its velocity (qvel[:2]) is large whenever the torso only rocks or spins
        speed = float(np.linalg.norm(self.torso_pos[:2] - before)) / self.dt
        r = self._w_move * min(speed, self._move_clip) + (r_foal - info["r_hint"])   # energy + jerk
        if self._w_hnov > 0:
            b = int(self.torso_pos[2] / 0.01)
            self._hcount[b] = self._hcount.get(b, 0) + 1
            r += self._w_hnov / np.sqrt(self._hcount[b])
        info.update(skill=self.skill, speed=speed)
        if self._archive_start > 0:
            self._record()
        self._countdown -= 1
        if self._countdown <= 0 and self._fixed is None:
            self._new_skill()
            obs = self._get_obs()
        return obs, r, False, False, info
