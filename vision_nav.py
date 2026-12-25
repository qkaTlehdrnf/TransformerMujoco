#!/usr/bin/env python
"""See, plan, walk: reach the goal through random obstacles using the head camera.

    camera (10 Hz)  ->  Eyes: depth image -> obstacle map, green glow -> goal position
    planner (10 Hz) ->  Navigator: shortest safe route over that map that the walker can
                        really follow (A* with its turning radius), then the direction to walk
    walker (50 Hz)  ->  the reinforcement-learned walking policy (foal_train.py)

Nothing here reads the simulator's obstacle list; that is only used for scoring
(share of runs that arrive, touches, path length against the true shortest path).

    python vision_nav.py eval --walker walker.pth --seeds 0:24            # with vision
    python vision_nav.py eval --walker walker.pth --seeds 0:24 --blind    # straight ahead
"""
import argparse
import heapq
import json
import shutil
import tempfile

import gym
import numba
import numpy as np
import torch as tc
from scipy import ndimage
from skimage.graph import MCP_Geometric
from tianshou.data import Batch, to_numpy

import custom_env  # noqa: F401
from custom_env.XiaoTianMorph import OBS_INDEX
from custom_env.XiaoTianVision import CAM_FOVY, CAM_H, CAM_W, CAM_YAW, HALF, ROBOT_RADIUS, wrap

CELL = 0.05
SPAN = HALF + 0.5                    # the map covers a little more than the yard
N = int(round(2 * SPAN / CELL))
SEE_EVERY = 5                        # control steps between images (10 Hz)


class Eyes:
    """Turns images into a map: log-odds of "occupied" per 5 cm cell, and the goal."""

    def __init__(self):
        self.logodds = np.zeros((N, N), np.float32)
        self.goal, self.goal_weight = None, 0.0
        self.bearings = []
        self.goal_far = False    # only its direction is known, it is out of depth range
        f = 0.5 * CAM_H / np.tan(np.radians(CAM_FOVY) / 2)
        u, v = np.meshgrid(np.arange(CAM_W) + 0.5 - CAM_W / 2, np.arange(CAM_H) + 0.5 - CAM_H / 2)
        self.rays = np.stack([u / f, -v / f, -np.ones_like(u)], -1)   # camera looks along -z

    @staticmethod
    def cell(xy):
        return np.clip(((np.asarray(xy) + SPAN) / CELL).astype(int), 0, N - 1)

    def look(self, frame):
        depth, pos = frame["depth"], frame["pos"]
        ok = np.isfinite(depth) & (depth > 0.05)
        pts = np.where(ok[..., None], depth[..., None], 0) * self.rays @ frame["rot"].T + pos
        rng = np.linalg.norm(pts[..., :2] - pos[:2], axis=-1)
        green = self._green(frame["rgb"])
        self._find_goal(pts, ok & green & (pts[..., 2] > 0.12))
        if self.goal is None or self.goal_far:
            self._goal_bearing(green & ~ok, frame)
        # obstacles: between ankle height and just above the robot, not its own legs
        own = frame["own"]
        solid = ok & ~green & ~own & (pts[..., 2] > 0.07) & (pts[..., 2] < 0.6) & (rng < 3.6)
        # free space: along every image column, up to the nearest solid point
        stop = np.sort(np.where(solid | own, rng, np.inf), axis=0)   # lower quartile, not the noisy minimum
        near = stop[np.sum(np.isfinite(stop), axis=0) // 4, np.arange(CAM_W)]
        floor = np.where(ok & (np.abs(pts[..., 2]) < 0.07), rng, 0).max(0)
        reach = np.minimum(np.minimum(near - 0.1, floor), 4.0)
        mid = self.rays[CAM_H // 2] @ frame["rot"].T
        ang = np.arctan2(mid[:, 1], mid[:, 0])
        r = np.arange(0.1, 4.0, CELL * 0.8)
        keep = r[:, None] < reach[None]
        free = pos[:2] + r[:, None, None] * np.stack([np.cos(ang), np.sin(ang)], -1)
        fc = np.unique(self.cell(free[keep]), axis=0)
        away = lambda c: np.linalg.norm(-SPAN + CELL * (c + 0.5) - pos[:2], axis=1)
        self.logodds[fc[:, 0], fc[:, 1]] -= np.where(away(fc) < 2.0, 0.45, 0.2)
        cells, count = np.unique(self.cell(pts[..., :2][solid]), axis=0, return_counts=True)
        cells = cells[count >= 2]
        self.logodds[cells[:, 0], cells[:, 1]] += np.where(away(cells) < 2.0, 0.9, 0.45)   # far readings are blurry
        np.clip(self.logodds, -2.5, 4.0, out=self.logodds)

    @staticmethod
    def _green(rgb):
        r, g, b = (rgb[..., i].astype(int) for i in range(3))
        return (g > 90) & (g > 2.4 * r) & (g > 1.5 * b)   # pure glow, not a blend of neon edges

    def _find_goal(self, pts, mask):
        if mask.sum() < 3:
            return
        p = np.median(pts[mask][:, :2], axis=0)
        w = 1.0 / (0.05 + np.linalg.norm(p - pts[mask][:, :2], axis=1).mean())
        if self.goal is None or self.goal_far or np.linalg.norm(p - self.goal) > 0.8:
            self.goal, self.goal_weight, self.goal_far = p, w, False
        else:   # running average that keeps following (odometry drifts)
            self.goal_weight = min(self.goal_weight + w, 6 * w)
            self.goal = self.goal + (p - self.goal) * w / self.goal_weight

    def _goal_bearing(self, mask, frame):
        if mask.sum() < 2:
            return
        d = np.median(self.rays[mask], axis=0) @ frame["rot"].T
        if d[2] < -0.02 * np.linalg.norm(d):   # below the horizon: a reflection, not the beacon
            return
        here, d = frame["pos"][:2], d[:2] / np.linalg.norm(d[:2])
        guess = here + 6.5 * d
        self.bearings = (self.bearings + [(here, d)])[-60:]
        dirs = np.array([b[1] for b in self.bearings])
        if np.degrees(np.arccos(np.clip(dirs @ d, -1, 1)).max()) > 10:   # seen from two sides: triangulate
            P = np.eye(2)[None] - dirs[:, :, None] * dirs[:, None, :]
            hit = np.linalg.solve(P.sum(0), np.einsum("nij,nj->i", P, np.array([b[0] for b in self.bearings])))
            if (hit - here) @ d > 3.0:
                guess = here + d * min((hit - here) @ d, 9.0)
        self.goal = np.clip(guess, -SPAN + .1, SPAN - .1)
        self.goal_far = True

    @property
    def occupied(self):
        return self.logodds > 0.8


_c = np.abs(-SPAN + CELL * (np.arange(N) + 0.5)) > HALF
OUTSIDE = _c[:, None] | _c[None]
TURNS = 36                           # headings in the route search (10 deg apart)


@numba.njit(cache=True)
def search_route(cost, togo, x, y, heading, pivots):
    """A* over position and heading, with the turns the walker can really make.

    cost: price per metre of every cell; togo: distance-to-goal field ignoring the
    heading (the heuristic). Moves: 15 cm forward, straight or on an arc (45 cm radius
    at the tightest), and a near-spot turn, which is dear because the walker may stall.
    Returns the route as rows (x, y, heading index, 1 if reached by a spot turn).
    """
    step, unit = 0.15, 2 * np.pi / TURNS
    moves = [(0, step, 0.0), (1, step, 0.01), (-1, step, 0.01), (2, step, 0.03), (-2, step, 0.03)]
    dear = 0.0 if pivots else 0.5    # legs just got stuck: spot turns only if nothing else works
    moves += [(3, 0.06, 0.16 + dear), (-3, 0.06, 0.12 + dear)]
    best = np.full((N, N, TURNS), np.inf)
    px, py, ph, pp, parent, gs = [x], [y], [int(np.round(heading / unit)) % TURNS], [0], [-1], [0.0]
    heap = [(togo[int((x + SPAN) / CELL), int((y + SPAN) / CELL)], 0)]
    end, near, near_h = 0, -1, np.inf
    for _ in range(60000):
        if not heap:
            break
        f, n = heapq.heappop(heap)
        i, j = int((px[n] + SPAN) / CELL), int((py[n] + SPAN) / CELL)
        if gs[n] > best[i, j, ph[n]] + 1e-9:
            continue
        if togo[i, j] < near_h:
            near_h, near = togo[i, j], n
        if togo[i, j] < 0.25:
            break
        for turn, ds, extra in moves:
            h = (ph[n] + turn) % TURNS
            a = (ph[n] + turn / 2) * unit
            nx, ny = px[n] + ds * np.cos(a), py[n] + ds * np.sin(a)
            i2, j2 = int((nx + SPAN) / CELL), int((ny + SPAN) / CELL)
            if not (0 <= i2 < N and 0 <= j2 < N):
                continue
            mi, mj = int(((nx + px[n]) / 2 + SPAN) / CELL), int(((ny + py[n]) / 2 + SPAN) / CELL)
            g = gs[n] + ds * 0.5 * (cost[i2, j2] + cost[mi, mj]) + extra
            if g < best[i2, j2, h] - 1e-6:
                best[i2, j2, h] = g
                px.append(nx); py.append(ny); ph.append(h); pp.append(1 if abs(turn) == 3 else 0)
                parent.append(n); gs.append(g)
                heapq.heappush(heap, (g + togo[i2, j2], len(px) - 1))
    end = near
    rows = []
    while end >= 0:
        rows.append((px[end], py[end], float(ph[end]), float(pp[end])))
        end = parent[end]
    out = np.empty((len(rows), 4))
    for k in range(len(rows)):
        for c in range(4):
            out[k, c] = rows[len(rows) - 1 - k][c]
    return out


class Navigator:
    """Chooses the walking direction from the map."""
    # Largest commands, relative to the heading. Measured on the walking policy: up to about
    # 55 deg it arcs smoothly; beyond that it turns almost on the spot but may stall.
    LIMITS = np.radians([-88, 74])
    SAFE = ROBOT_RADIUS + 0.03

    def __init__(self):
        self.eyes = Eyes()
        self.bias, self.cmd, self.path = 0.0, None, None
        self._last_xy = self._last_heading = None
        self.side = None         # which way to circle while looking for the goal
        self.no_sharp = False    # set for a while after the legs got stuck
        self.turned, self._explore = 0.0, None

    def _frontier(self, here, dist):
        if self._explore is not None and np.linalg.norm(self._explore - here) > 0.7:
            return self._explore
        lo = self.eyes.logodds
        edge = (lo < -0.4) & ndimage.binary_dilation(np.abs(lo) < 0.2, iterations=2) & (dist > 0.5)
        ij = np.argwhere(edge)
        if not len(ij):
            return None
        xy = -SPAN + CELL * (ij + 0.5)
        far = np.linalg.norm(xy - here, axis=1)
        # a big unseen area behind the edge, not too far away
        unseen = ndimage.uniform_filter((np.abs(lo) < 0.2).astype(float), 31)[ij[:, 0], ij[:, 1]]
        self._explore = xy[np.argmax(unseen - 0.12 * np.abs(far - 2.0) - 1.0 * (far < 1.2))]
        return self._explore

    def _fields(self):
        dist = ndimage.distance_transform_edt(~self.eyes.occupied) * CELL
        # cost per metre: blocked when the body would touch, dearer when close
        cost = 1.0 + 5.0 * np.clip((self.SAFE + 0.2 - dist) / 0.2, 0, 1) ** 2
        cost[dist < self.SAFE] = 10.0   # a squeeze: the map draws obstacles a little too thick
        cost[dist < self.SAFE - 0.08] = 60.0   # finite, so a robot that got too close can still leave
        cost[self.eyes.occupied] = 500.0
        cost[OUTSIDE] = 500.0              # the yard's outline is known
        cost[np.abs(self.eyes.logodds) < 0.2] *= 1.08   # slightly prefer ground already seen
        return dist, cost

    def decide(self, x, y, heading):
        """Returns the world direction to walk in (in the robot's own odometry frame)."""
        here = np.array([x, y])
        if self._last_xy is not None and self.cmd is not None:
            move = here - self._last_xy
            if np.linalg.norm(move) > 0.05 and abs(wrap(self.cmd - heading)) < 0.35:
                err = wrap(np.arctan2(move[1], move[0]) - self.cmd)   # the gait veers a little
                self.bias = float(np.clip(self.bias + 0.08 * (err - self.bias), -0.35, 0.35))
        self._last_xy = here
        dist, cost = self._fields()
        if self.eyes.goal_far and np.linalg.norm(self.eyes.goal - here) < 1.2:   # a wrong guess
            self.eyes.goal, self.eyes.goal_far, self.eyes.bearings, self._explore = None, False, [], None
        goal = self.eyes.goal
        if goal is None:
            self.turned += abs(wrap(heading - self._last_heading)) if self._last_heading is not None else 0
            if self.turned > 2 * np.pi:   # looked all around: go where the map is still empty
                goal = self._frontier(here, dist)
        self._last_heading = heading
        if goal is None:   # not seen yet: walk a tight circle and look around
            goal = self._look_around(here, heading, dist)
            self.path = None
        if self.path is not None:   # stick to the chosen route unless another is clearly shorter
            c = Eyes.cell(self.path)
            on = np.zeros((N, N), bool)
            on[c[:, 0], c[:, 1]] = True
            cost = np.where(ndimage.binary_dilation(on, iterations=4), 0.85, 1.0) * cost
        field, _ = MCP_Geometric(cost).find_costs([tuple(Eyes.cell(goal))])
        route = search_route(cost, field * CELL, x, y, heading, not self.no_sharp)
        self.path = route[:, :2]
        self.cmd = self._follow(route, here, heading)
        return heading + float(np.clip(wrap(self.cmd - self.bias - heading), *self.LIMITS))

    def _look_around(self, here, heading, dist):
        """A point to the side and behind, so that heading for it keeps the robot circling."""
        dist = np.minimum(dist, (HALF - np.abs(-SPAN + CELL * (np.arange(N) + 0.5)))[:, None])
        dist = np.minimum(dist, (HALF - np.abs(-SPAN + CELL * (np.arange(N) + 0.5)))[None])
        spots = {}
        for side in (-1, 1):
            a = heading + side * np.radians([70, 90, 110, 130, 150])
            p = here + 0.9 * np.stack([np.cos(a), np.sin(a)], -1)
            room = np.minimum(self._sample(dist, p), 0.8)
            spots[side] = (room.max(), p[np.argmax(room)])
        if self.side is None or spots[self.side][0] < 0.45 and spots[-self.side][0] > 0.6:
            self.side = -1 if spots[-1][0] >= spots[1][0] - 0.05 else 1   # right turns are tighter
        return spots[self.side][1]

    def _follow(self, route, here, heading):
        """Direction to command so that the walker stays on the route."""
        gone = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(route[:, :2], axis=0), axis=1))])
        unit = 2 * np.pi / TURNS
        first = route[1:4]
        if len(first) and first[:, 3].sum() >= 2:   # the route begins by turning on the spot
            left = wrap(first[-1, 2] * unit - route[0, 2] * unit) > 0
            return float(wrap(heading + np.radians(72 if left else -80)))
        ahead = route[min(np.searchsorted(gone, 0.45), len(route) - 1), :2] - here
        if np.linalg.norm(ahead) < 0.05:
            return heading
        # the walker turns at about 1.4 x the commanded offset per second
        off = 1.6 * wrap(np.arctan2(ahead[1], ahead[0]) - heading)
        return float(wrap(heading + np.clip(off, np.radians(-60), np.radians(55))))

    def way_out(self, x, y, heading):
        """Offset from the heading that leads away from whatever is closest."""
        dist = ndimage.distance_transform_edt(~self.eyes.occupied) * CELL
        off = np.radians(np.arange(-55, 56, 11))
        tip = np.array([x, y]) + 0.35 * np.stack([np.cos(heading + off), np.sin(heading + off)], -1)
        return float(off[np.argmax(self._sample(dist, tip) - 0.05 * np.abs(off))])

    @staticmethod
    def _sample(field, pts):
        c = Eyes.cell(pts)
        return field[c[..., 0], c[..., 1]]


class Walker:
    def __init__(self, path, env):
        from foal_train import build, load
        self.policy = build(argparse.Namespace(hidden=[256, 256], lr=3e-4, curiosity=0.0), env)
        with tempfile.TemporaryDirectory() as d:   # load() writes a scratch file next to the weights
            load(self.policy, shutil.copy(path, d))
        self.policy.eval()

    def __call__(self, obs):
        with tc.no_grad():
            return self.policy.map_action(to_numpy(self.policy(Batch(obs=obs[None], info={})).act))[0]


def make_env(**kw):
    return gym.make("custom_env:XiaoTianVision-v0", disable_env_checker=True, **kw)


def run(env, walker, seed, blind=False, seconds=40, on_step=None, stander=None):
    obs, _ = env.reset(seed=seed)
    u = env.unwrapped
    nav, track, info = Navigator(), [u.torso_pos[:2].copy()], {}
    seen_at, getting_up, falls = None, False, 0
    level, lying, kick, action_kick = 0, 0, np.random.default_rng(seed), np.zeros(21)
    tries, stuck_at, free_until, escape, remedy = 0, 0, 0, None, None
    for k in range(int(seconds / u.dt)):
        if blind:      # baseline: told where the goal is, but sees no obstacles
            direction = np.arctan2(*(u.goal_xy - u.torso_pos[:2])[::-1])
        elif k % SEE_EVERY == 0:
            x, y, heading = u.believed_pose()
            frame = u.see()
            nav.eyes.look(frame)
            direction = nav.decide(x, y, heading) - u._odo_yaw_err   # body-relative command
            if seen_at is None and nav.eyes.goal is not None:
                seen_at = k * u.dt
        if k < 45 or k < free_until + 25:   # setting off: no sharp turn in the first steps
            direction = u.heading + np.clip(wrap(direction - u.heading), -0.42, 0.42)
        u.command(direction)
        g = u._yaw_frame().T @ np.array([np.cos(direction), np.sin(direction)])
        obs[OBS_INDEX["goal"]] = (*g, 3.0)
        # tipping over, or legs tangled in a standstill: shake them free, a different way each time
        if k >= free_until and k > 60 and u.upright > 0.3 and (
                u.upright < 0.6 or np.linalg.norm(track[-1] - track[-60]) < 0.12
                or k > free_until + 130 and np.linalg.norm(track[-1] - track[-130]) < 0.3):
            tries, stuck_at, free_until, escape = tries + 1, k, k + 60, None
            remedy = ("stand" if u.upright < 0.6 else ("side", "kick", "stander", "stand")[(tries - 1) % 4])
        unstick = k < free_until and not getting_up
        nav.no_sharp = tries > 0 and k < free_until + 250
        # fallen: the stand-up policy takes over until the robot is on its legs again
        if u.upright < 0.3 and stander is not None and not getting_up:
            getting_up, falls = True, falls + 1
        elif getting_up:   # belly down again for half a second: finish with the standing pose
            level = level + 1 if u.upright > 0.85 else 0
            if level > 25:
                getting_up, level = False, 0
                stuck_at, free_until, escape, unstick, remedy = k, k + 80, None, True, "stand"
        lying = lying + 1 if getting_up and u.upright < 0.3 else 0
        if getting_up:
            action = stander(obs)
            if lying > 150 and lying % 150 < 40:   # still on its back: kick about, then try again
                action = kick.uniform(-1, 1, 21) if lying % 10 == 0 or lying == 151 else action_kick
                action_kick = action
        elif unstick and remedy == "stand" and k < stuck_at + 40:
            action = u.stand_action(min(1.0, (k - stuck_at) / 25))
        elif unstick and remedy == "stander" and stander is not None and k < stuck_at + 40:
            action = stander(obs)
        elif unstick and remedy == "kick" and k < stuck_at + 15:
            action = np.append(kick.uniform(-0.6, 0.6, 20), 0.0)
        else:
            if unstick:   # then set off towards open ground
                if escape is None:
                    escape = 0.6 if remedy == "side" else 0.0 if blind else nav.way_out(*u.believed_pose())
                obs[OBS_INDEX["goal"]] = (np.cos(CAM_YAW + escape), np.sin(CAM_YAW + escape), 3.0)
            action = walker(obs)
        obs, _, done, _, info = env.step(action)
        track.append(u.torso_pos[:2].copy())
        if on_step:
            on_step(k, u, nav, track, info)
        if done or (stander is None and info["up"] < 0):
            break
    track = np.array(track)
    walked = float(np.linalg.norm(np.diff(track[::10], axis=0), axis=1).sum())
    return dict(seed=seed, arrived=bool(info["arrived"]), unstuck=tries, falls=falls if stander else int(info["up"] < 0), hits=int(info["hits"]),
                time=round((k + 1) * u.dt, 1), walked=round(walked, 2), shortest=round(u.shortest, 2),
                goal_dist=round(info["goal_dist"], 2), seen_at=seen_at, n=len(u.obstacles))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["eval"])
    p.add_argument("--walker", required=True)
    p.add_argument("--stander", help="stand-up policy used after a fall")
    p.add_argument("--seeds", default="0:8")
    p.add_argument("--blind", action="store_true")
    args = p.parse_args()
    tc.set_num_threads(1)
    env = make_env()
    walker = Walker(args.walker, env)
    stander = Walker(args.stander, env) if args.stander else None
    for s in range(*map(int, args.seeds.split(":"))):
        print(json.dumps(run(env, walker, s, args.blind, stander=stander)), flush=True)


if __name__ == "__main__":
    main()
