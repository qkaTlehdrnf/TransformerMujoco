# Changing form to move through varied terrain

Goal: XiaoTian moves in several different ways and picks (and changes into) the
form that suits the ground in front of it.

## 1. The forms

| Form | What it looks like | Good at | Keyframe |
| --- | --- | --- | --- |
| `crawl` | legs spread flat, 7.7 cm tall | getting under low ceilings | `flat` |
| `walk` | four-legged stance, torso COM 20 cm up | steps, bumps | `stand` |
| `roll` | the two legs on each side close into a ring (the `wheel_robot/` shape), the whole robot rolls | fast and cheap on flat ground | `ring` |

The ring is the same shape as the `wheel_robot/` model, which is the same CAD
exported in wheel mode. `tools/make_morph_model.py` fits the 20-motor model to it
(0.5 mm per link), and finds by optimisation the flattest posture (crawl) and a
four-legged stance with the COM 20 cm up and over the feet (walk). To reach the ring
the 20-motor model needs wider joint ranges than the walking model has, mainly
`joint_x3` (arm4 → arm3) turning both ways. The owner confirmed (2026-12-15)
that the real servos reach these angles. The generated model is
`custom_env/assets/mjmodel_morph.xml`; the original `mjmodel.xml` is unchanged.

Moving between forms was checked with plain joint-space interpolation over one
second (rest → ring, crawl → ring, ring → flat, rest → flat): every
transformation ends in the target form (score ≥ 0.95) without falling over.

## 2. Environment (`custom_env/XiaoTianMorph.py`)

* **Action** (21, 50 Hz): 20 joint offsets (±0.5 rad) around the commanded
  form's posture, tracked by PD control within the 5 Nm motor limit, plus one
  "transform speed" (−1 = wait, 1 = glide to the new form's posture in ~0.3 s).
  The policy therefore decides *when* to transform (e.g. roll the ring until the
  torso is upright before opening into legs, or it lands upside down) and *how*
  to move in each form (push off, rock, shift weight).
  First attempt used absolute joint targets over the full range: in 30k steps
  SAC never found the ring posture (the form reward is too sparse), so the forms
  are now given as postures and the policy learns everything around them.
* **Course**: each episode builds a 3 m course along +x from segments
  `flat`, `rough` (1–3 cm bumps), `step` (3–7 cm step up), `tunnel` (13–17 cm
  ceiling), from a pool of boxes moved on reset. Goal at the end. Random heading
  and start form.
* **Observation** (133): gravity in body frame, body velocities, torso height,
  joint angles and speeds, last action, goal direction and distance, commanded
  form (one-hot), current form scores, and a terrain scan of 9 × 3 points from
  20 cm behind to 60 cm ahead: ground height and ceiling clearance at each.

## 3. Reward

Form scores, each in [0, 1]:

* `crawl` = (robot's highest point: 1 under 12 cm, 0 at 27 cm)² × |upright|
* `walk` = torso rise from 9 cm to 20 cm × upright × (1 − roll)
* `roll` = exp(−mean joint error to the ring² / 0.3) × (1 − |axle tilt|): the ring
  must stand on its rim, lying on its side scores 0 (side-to-side balance)

**Low level** (per 20 ms step, commanded form `z`):

```
r = 2.0 · clip(v_goal, −0.5, 0.5) · form_z     move towards the goal, only counts in form z
  + 0.3 · form_z                                 be in the commanded form
  − 0.002 · P                                    mechanical power Σ|τ·q̇| in W
  − 0.02 · mean(Δaction²)                        smooth actions
  + 20 when the goal is reached
```

Gating progress by `form_z` is what makes the policy learn a gait *per form*:
rolling forward while told to crawl earns nothing. When the command changes
mid-episode the fastest way back to reward is to transform, so the same policy
learns the transformations.

**High level** (per 0.5 s decision):

```
R = 10 · progress (m) − 0.01 · energy (J) − 0.2 if the form changed + 10 at the goal
```

Nothing says which form fits which terrain. Energy is what separates them on open
ground (rolling is cheaper than walking), and geometry decides the rest (only the
flat crawl fits under a tunnel, a ring cannot climb a 5 cm step).

## 4. Architecture

```
            terrain scan, attitude, form scores, goal
                         │
               ┌─────────▼─────────┐  every 0.5 s
   high level  │  DQN: Q(s, form)   │  {crawl, walk, roll}
               └─────────┬─────────┘
                         │ commanded form (one-hot)
               ┌─────────▼─────────┐  50 Hz
   low level   │  SAC actor 256×256 │  ← joints, velocities, goal, terrain scan
               └─────────┬─────────┘
                         │ 20 offsets + transform speed
      form posture (flat / stand / ring, gliding) + offsets = joint targets
                     PD controller → torques (±5 Nm)
```

Training (`morph_train.py`):

1. `low`: SAC on `XiaoTianMorph-v0` (mostly flat, some bumps and tunnels). The
   commanded form is random and changes with probability 0.004 per step (about
   every 5 s), starts are random among rest / flat / stand / ring.
2. `high`: the low level is frozen; DQN on `XiaoTianMorphCourse-v0` (2–3 hard
   segments per course).
3. `eval`: runs courses with the learned selector, a fixed form, or a hand-written
   rule (tunnel → crawl, bumps/step → walk, else roll) as a baseline, prints which
   form was used on which terrain and saves a GIF.

## 5. What to try next

* Longer low-level training (≥ 1 M steps) on more CPUs; it is the bottleneck.
* Separate low-level policies per form if one network struggles with all three.
* Unsupervised skill discovery (DIAYN-style: a discriminator tells skills apart
  from the robot's shape, the policy is paid for being distinguishable) to find
  ways of moving beyond the three designed forms. That fits the "newborn foal"
  idea: the curiosity autoencoder in `curiosity.py` can be added to the low level.
* Real-robot limits: servo ranges for the ring, and torque/speed limits.

## 6. First results (2026-12-14, 4-CPU cloud box)

* All forms and transformations work when driven by posture alone (no learning):
  rest → ring, crawl → ring, ring → flat, rest → flat, rest → stand.
* Opening the ring into legs while the torso is sideways or upside down lands the
  robot upside down. That is why the policy controls *when* to transform.
* The ring tips over sideways easily (14 cm wide, 28 cm tall). A quick random
  search over a simple rocking controller only moved it 5–7 cm/s, mostly by
  tipping and scooting rather than rolling. Rolling needs side-to-side balance,
  e.g. by moving the hips (joint_1..4).
* SAC on the low level for 80k (all forms) and 70k (roll only) steps did not yet
  beat simply holding the commanded form. The first attempt, with absolute joint
  targets, never found the ring at all. More training (≥ 1 M steps) and the ideas
  in section 5 are the next step.

## 7. Long runs (2026-12-15)

* Run 1 (lr 1e-3) diverged: the critics' Q grew to ~1000 against a real maximum
  of ~150. Fixed by scaling and clipping the observed body velocities and
  lr 3e-4.
* **Roll specialist** (`--mode roll`): at ~690k steps it rolls as a ring standing
  on its rim and finishes the 3 m course at ~0.44 m/s using ~35 W (test reward
  ~280 vs ~140 for just holding the ring). Obstacles did not collide yet (see
  below), so this is flat-ground rolling.
* One policy for all forms, ~900k steps: holds each form well but barely moves
  in crawl or walk (rolls at ~0.06 m/s). So the low level is now trained as one
  specialist per form (`--mode crawl`, `--mode walk`, `--mode roll`); every
  specialist still starts from random forms, so it learns to transform into its
  own form. The high level and `eval` take them as
  `--low crawl=c.pth,walk=w.pth,roll=r.pth`.
* **Bug, fixed 2026-12-15 11:45 UTC**: the terrain boxes were geoms of the world
  body moved at runtime. MuJoCo culls collisions with each body's bounding volume
  tree, built at compile time, so steps, bumps and tunnels never touched the
  robot and every result on obstacles before this was invalid. Each box now has
  its own body whose bounding volume is updated on reset. With collisions
  working (specialists trained on flat ground): a 13 cm tunnel lets only the
  crawl form through, a 5 cm step stops crawl and roll, walk climbed it 1 time in
  3. The specialists were resumed on the real obstacles.
