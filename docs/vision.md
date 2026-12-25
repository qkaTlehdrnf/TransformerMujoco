# Seeing and avoiding obstacles

`XiaoTianVision-v0` is a walled 10 x 10 m yard. Every reset draws 14-20 obstacles (crates,
pillars, barrels, barriers, slabs), a start, a heading and a glowing goal 6-8.5 m away. Maps
where the straight line is free, or that have no way through, are redrawn.

| Part | File | What it does |
|---|---|---|
| Arena and camera head | `tools/make_arena.py` -> `custom_env/assets/scene_arena.xml` | textures, lights, obstacle pool, camera (83 x 58 deg) |
| Environment | `custom_env/XiaoTianVision.py` | random maps, `see()`, drifting odometry, scoring |
| Eyes, route, driving | `vision_nav.py` | depth -> map, green glow -> goal, A* with the walker's turning radius |
| Walking | policy from `foal_train.py` | learned joint control; takes only a direction |
| Film | `vision_video.py` | chase camera, robot view, depth, map |

    python tools/make_arena.py     # only after changing the arena
    python vision_nav.py eval --walker walker.pth --stander stander.pth --seeds 5000:5048
    python vision_nav.py eval --walker walker.pth --stander stander.pth --seeds 5000:5048 --blind
    python vision_video.py --walker walker.pth --stander stander.pth --seed 5008 --out run.mp4 --font <Korean font>

## Result (seeds 5000-5047, not used for tuning, 40 s limit)

| | arrived | arrived without a touch | path / shortest (mean, median) | time (mean) |
|---|---|---|---|---|
| with vision | 44/48 | 37/48 | 1.30, 1.22 | 17.0 s |
| blind, told where the goal is | 21/48 | 0/48 | 1.11, - | 22.4 s |

"Shortest" is computed on the true map, which the robot does not have.

## What is assumed

- Seeing is colour and geometry, not a learned network; walking is learned.
- Depth noise grows with distance squared; odometry drifts (2 % scale, slow yaw drift).
  Tilt and camera mounting are exact. The yard's outer outline is given to the planner.
- The camera head has no weight and no collisions. Obstacles do not move.
- The walker stalls or tips on turns above about 55 deg. `vision_nav.run` frees tangled legs and
  calls the stand-up policy after a fall; the remaining failures all involve such stalls.
- `turn_prob` in the foal env trains sharp turns; one hour of fine-tuning made the walker worse.
