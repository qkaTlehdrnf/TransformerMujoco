#!/usr/bin/env python
"""Generate the vision arena: a night-time test yard with a pool of obstacles.

Writes, under custom_env/assets/:
    arena/*.png          procedural textures
    mjmodel_vision.xml   the realistic robot (mjmodel_real.xml) plus a camera head
    scene_arena.xml      floor, walls, lights, obstacle pool, goal beacon

XiaoTianVisionEnv moves the obstacles around on every reset. Geom groups:
    0 robot, 2 floor and walls, 3 robot collision pieces (hidden),
    4 obstacles and goal, 5 light effects (seen by the viewer, not by the robot's camera)
The walking policy's terrain scan only looks at groups 1 and 2, so it cannot feel
the obstacles in advance: they are found through the camera or not at all.

    python tools/make_arena.py
"""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

A = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "custom_env", "assets")
T = os.path.join(A, "arena")
HALF = 5.0                    # m, half side of the arena
CAM_YAW = np.radians(120.0)   # the walking policy travels along this body direction
CAM_PITCH = np.radians(8.0)   # looking slightly down
CAM_FOVY = 58.0               # with a 16:10 image: 83 deg wide, like a RealSense D435

CYAN, AMBER, GREEN = "0.1 0.85 1 1", "1 0.55 0.1 1", "0.05 1 0.35 1"


def noise(n, scales, seed):
    rng, out = np.random.default_rng(seed), np.zeros((n, n))
    for s, w in scales:
        im = Image.fromarray((rng.random((s, s)) * 255).astype(np.uint8))
        out += w * np.asarray(im.resize((n, n), Image.BICUBIC), float) / 255
    return out / sum(w for _, w in scales)


def shade(base, tex, amount):
    return np.clip(np.array(base)[None, None] * (1 - amount / 2 + amount * tex[..., None]), 0, 255).astype(np.uint8)


def textures():
    os.makedirs(T, exist_ok=True)
    # floor: one 2 m square = 4 x 4 worn plates, with a glowing line around the square
    n = 1024
    im = Image.fromarray(shade((58, 66, 80), noise(n, [(8, 1), (32, 1), (256, .7), (1024, .5)], 1), 0.7))
    d = ImageDraw.Draw(im)
    for i in range(0, n + 1, n // 4):
        d.line([(i, 0), (i, n)], fill=(20, 23, 30), width=6)
        d.line([(0, i), (n, i)], fill=(20, 23, 30), width=6)
    for i in range(4):
        for j in range(4):
            for a in (22, 234):
                for b in (22, 234):
                    x, y = i * 256 + a, j * 256 + b
                    d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(28, 32, 40))
    glow = Image.new("RGB", (n, n))
    g = ImageDraw.Draw(glow)
    g.rectangle([0, 0, n - 1, n - 1], outline=(20, 150, 190), width=7)
    soft = np.asarray(glow.filter(ImageFilter.GaussianBlur(14)), float)
    im = np.asarray(im, float) + 1.3 * soft + np.asarray(glow, float)
    Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).save(os.path.join(T, "floor.png"))

    n = 512
    # crate: planks in a frame with a cross brace
    im = Image.fromarray(shade((150, 98, 54), noise(n, [(16, 1), (128, 1)], 2), 0.5))
    streak = np.repeat(np.random.default_rng(3).random((n, 1)), n, 1)
    im = Image.fromarray(np.clip(np.asarray(im, float) * (0.82 + 0.3 * streak[..., None]), 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for y in range(0, n, 86):
        d.line([(0, y), (n, y)], fill=(58, 34, 18), width=5)
    d.line([(40, 40), (n - 40, n - 40)], fill=(64, 38, 20), width=64)
    d.line([(40, 40), (n - 40, n - 40)], fill=(172, 116, 66), width=52)
    d.rectangle([0, 0, n - 1, n - 1], outline=(64, 38, 20), width=58)
    d.rectangle([0, 0, n - 1, n - 1], outline=(178, 122, 70), width=50)
    for a in (25, n - 25):
        for b in (25, n // 2, n - 25):
            d.ellipse([a - 7, b - 7, a + 7, b + 7], fill=(70, 70, 74))
    im.save(os.path.join(T, "crate.png"))
    # concrete
    c = noise(n, [(6, 1), (24, .8), (512, .5)], 4)
    im = Image.fromarray(shade((128, 132, 140), c, 0.6))
    d = ImageDraw.Draw(im)
    for x in (128, 384):
        for y in (128, 384):
            d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=(62, 64, 70))
    im.save(os.path.join(T, "concrete.png"))
    # hazard stripes
    im = Image.new("RGB", (n, n), (238, 170, 20))
    d = ImageDraw.Draw(im)
    for k in range(-n, n, 128):
        d.polygon([(k, n), (k + 64, n), (k + 64 + n, 0), (k + n, 0)], fill=(24, 24, 27))
    im = np.asarray(im, float) * (0.72 + 0.45 * noise(n, [(12, 1), (256, 1)], 5)[..., None])
    Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).save(os.path.join(T, "hazard.png"))
    # barrel: ribbed painted steel (v runs along the cylinder)
    base = shade((150, 34, 30), noise(n, [(10, 1), (300, .6)], 6), 0.6).astype(float)
    y = np.arange(n) / n
    rib = 1 + 0.45 * np.exp(-((y[:, None] - np.array([.04, .35, .65, .96])) / 0.018) ** 2).sum(1)
    base *= rib[:, None, None]
    base[int(.43 * n):int(.57 * n)] = base[int(.43 * n):int(.57 * n)] * 0.15 + 185
    Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).save(os.path.join(T, "barrel.png"))


def robot():
    xml = open(os.path.join(A, "mjmodel_real.xml")).read()
    com = np.array([0.0499504, -0.243547, 0.490316])   # torso centre of mass in its body frame
    f = np.array([np.cos(CAM_YAW), np.sin(CAM_YAW), 0.0])
    right = np.array([f[1], -f[0], 0.0])
    up = np.cos(CAM_PITCH) * np.array([0, 0, 1.0]) + np.sin(CAM_PITCH) * f
    s = lambda v: " ".join(f"{x:.5f}" for x in v)
    head = com + [0, 0, 0.135]
    q = f"{np.cos(CAM_YAW / 2):.5f} 0 0 {np.sin(CAM_YAW / 2):.5f}"
    vis = 'class="visual" mass="0"'
    parts = f"""
      <!-- camera head (tools/make_arena.py); weightless and without collisions -->
      <camera name="eye" pos="{s(head + 0.045 * f)}" xyaxes="{s(right)} {s(up)}" fovy="{CAM_FOVY}" />
      <geom {vis} type="cylinder" fromto="{s(com + [0, 0, 0.03])} {s(head)}" size="0.011" rgba="0.15 0.16 0.18 1" />
      <geom {vis} type="box" pos="{s(head)}" quat="{q}" size="0.022 0.05 0.018" rgba="0.12 0.13 0.15 1" />
      <geom {vis} type="ellipsoid" pos="{s(head + 0.022 * f + 0.028 * right)}" quat="{q}" size="0.005 0.012 0.012" material="neon_cyan" />
      <geom {vis} type="ellipsoid" pos="{s(head + 0.022 * f - 0.028 * right)}" quat="{q}" size="0.005 0.012 0.012" material="neon_cyan" />
"""
    k = xml.index("<freejoint />") + len("<freejoint />")
    open(os.path.join(A, "mjmodel_vision.xml"), "w").write(xml[:k] + parts + xml[k:])


MESHES = {}


def prism(name, half=None, radius=None, height=None, tile=1.0, n=40):
    """Mesh with proper texture coordinates (MuJoCo stretches textures on long boxes)."""
    V, UV, F = [], [], []

    def quad(p, uv):
        k = len(V)
        V.extend(p); UV.extend(uv)
        F.extend([(k, k + 1, k + 2), (k, k + 2, k + 3)])

    if half:
        hx, hy, hz = half
        c = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
        for i in range(4):
            a, b = c[i], c[(i + 1) % 4]
            L = 2 * (hx if i % 2 == 0 else hy) / tile
            quad([(*a, -hz), (*b, -hz), (*b, hz), (*a, hz)], [(0, 1), (L, 1), (L, 1 - 2 * hz / tile), (0, 1 - 2 * hz / tile)])
        for z, cc in ((hz, c), (-hz, c[::-1])):
            quad([(*q, z) for q in cc], [((q[0] + hx) / tile, (q[1] + hy) / tile) for q in cc])
    else:
        hz, t = height / 2, np.linspace(0, 2 * np.pi, n + 1)
        for a, b in zip(t[:-1], t[1:]):
            pa, pb = (radius * np.cos(a), radius * np.sin(a)), (radius * np.cos(b), radius * np.sin(b))
            u0, u1 = a / np.pi, b / np.pi
            quad([(*pa, -hz), (*pb, -hz), (*pb, hz), (*pa, hz)], [(u0, 1), (u1, 1), (u1, 0), (u0, 0)])
            for z, (p, q) in ((hz, (pa, pb)), (-hz, (pb, pa))):   # caps: plain paint from one spot
                k = len(V)
                V.extend([(0, 0, z), (*p, z), (*q, z)]); UV.extend([(.5, .2)] * 3)
                F.append((k, k + 1, k + 2))
    f = lambda rows, fmt: " ".join(fmt.format(v) for r in rows for v in r)
    MESHES[name] = (f'<mesh name="{name}" vertex="{f(V, "{:.4g}")}" '
                    f'texcoord="{f(UV, "{:.4g}")}" face="{f(F, "{}")}" />')
    return name


def textured(geom, z, mesh, material):
    """An invisible collision geom plus the mesh that is seen in its place."""
    return (f'<geom group="3" friction="0.5 0.005 0.0001" pos="0 0 {z}" {geom} />'
            f'<geom group="4" contype="0" conaffinity="0" type="mesh" mesh="{mesh}" pos="0 0 {z}" material="{material}" />')


def obstacles():
    """[(name, footprint, xml)], footprint = ("box", hx, hy) or ("disc", r)."""
    out = []
    g = 'group="4" friction="0.5 0.005 0.0001"'
    fx = 'group="4" contype="0" conaffinity="0"'
    for i, h in enumerate((0.2, 0.25, 0.25, 0.3, 0.3, 0.2)):
        x = f'<geom {g} type="box" pos="0 0 {h}" size="{h} {h} {h}" material="crate" />'
        if i in (1, 3):   # a smaller crate on top, turned a little
            t = 0.16
            x += f'<geom {g} type="box" pos="0.03 0.02 {2 * h + t}" euler="0 0 0.4" size="{t} {t} {t}" material="crate" />'
        out.append(("crate", ("box", h, h), x))
    for i, (r, h) in enumerate(((.16, .55), (.2, .7), (.24, .9), (.16, .8), (.28, .6), (.2, 1.0))):
        x = f'<geom {g} type="cylinder" pos="0 0 {h / 2}" size="{r} {h / 2}" material="concrete" />'
        for z in (0.12, h - 0.06):
            x += f'<geom {fx} type="cylinder" pos="0 0 {z}" size="{r + .006} 0.014" material="neon_{("cyan", "amber")[i % 2]}" />'
        out.append(("pillar", ("disc", r + .006), x))
    for r in (.2, .2, .2, .2):
        x = textured(f'type="cylinder" size="{r} 0.3"', 0.3, prism("m_barrel", radius=r, height=0.6), "barrel")
        out.append(("barrel", ("disc", r), x))
    for hx in (.45, .6, .75, .45, .6):
        x = textured(f'type="box" size="{hx} 0.1 0.21"', 0.21,
                     prism(f"m_barrier{int(hx * 100)}", half=(hx, .1, .21), tile=0.42), "hazard")
        x += f'<geom {fx} type="box" pos="0 0 0.43" size="{hx} 0.03 0.01" material="neon_amber" />'
        out.append(("barrier", ("box", hx, .1), x))
    for hx in (.5, .7, .9):
        x = textured(f'type="box" size="{hx} 0.12 0.45"', 0.45,
                     prism(f"m_slab{int(hx * 100)}", half=(hx, .12, .45), tile=0.9), "slab")
        x += f'<geom {fx} type="box" pos="0 0 0.8" size="{hx + .004} 0.124 0.012" material="neon_cyan" />'
        out.append(("slab", ("box", hx, .12), x))
    return out


def scene():
    pool, foot = [], []
    for i, (kind, fp, x) in enumerate(obstacles()):
        pool.append(f'    <body name="block{i}" pos="0 0 -20">{x}</body>')
        foot.append(f'{kind}:{fp[0]}:' + ",".join(str(v) for v in fp[1:]))
    legacy = "\n".join(   # terrain pool expected by XiaoTianMorphEnv; stays under the floor here
        f'    <body name="{n}{i}" pos="0 0 -20"><geom name="{n}{i}" type="box" size="0.05 0.05 0.01" group="{gr}" rgba="0 0 0 0" /></body>'
        for n, c, gr in (("obs", 32, 2), ("ceil", 6, 1)) for i in range(c))
    H, w = HALF + 0.1, []
    for x, y, hx, hy in ((H, 0, .1, H + .1), (-H, 0, .1, H + .1), (0, H, H + .1, .1), (0, -H, H + .1, .1)):
        w.append(f'    <geom type="box" pos="{x} {y} 0.3" size="{hx} {hy} 0.3" group="3" />')
        mesh = prism(f"m_wall{int(hx > hy)}", half=(hx, hy, .3), tile=1.0)
        w.append(f'    <geom type="mesh" mesh="{mesh}" pos="{x} {y} 0.3" material="wall" group="4" contype="0" conaffinity="0" />')
        w.append(f'    <geom type="box" pos="{x} {y} 0.61" size="{max(hx - .06, .04)} {max(hy - .06, .04)} 0.012" material="neon_cyan" group="4" contype="0" conaffinity="0" />')
    fx = 'group="4" contype="0" conaffinity="0"'
    beam = 'group="5" contype="0" conaffinity="0"'
    rings = "".join(f'<geom {beam} type="cylinder" pos="0 0 0.004" size="{r} 0.003" rgba="0.05 1 0.35 {a}" />'
                    for r, a in ((.55, .10), (.42, .14), (.3, .2)))
    xml = f"""<!-- Generated by tools/make_arena.py: do not edit by hand. -->
<mujoco model="XiaoTianArena">
  <option viscosity="0.1" integrator="RK4" timestep="0.001" gravity="0 0 -9.81" cone="elliptic" impratio="10" />
  <include file="mjmodel_vision.xml" />
  <statistic center="0 0 0.3" extent="4" />
  <custom><text name="footprints" data="{' '.join(foot)}" /></custom>
  <contact>
    <exclude body1="arm4" body2="arm1_3" />
    <exclude body1="arm1" body2="arm4_3" />
    <exclude body1="arm4_2" body2="arm1_4" />
    <exclude body1="arm1_2" body2="arm4_4" />
  </contact>
  <visual>
    <global offwidth="1920" offheight="1080" azimuth="120" elevation="-20" />
    <headlight diffuse="0.12 0.13 0.16" ambient="0.2 0.22 0.27" specular="0 0 0" />
    <map znear="0.004" zfar="12" shadowclip="1.2" shadowscale="0.7" haze="0.4" fogstart="2" fogend="6" />
    <quality shadowsize="8192" offsamples="8" />
    <rgba haze="0.04 0.07 0.13 1" fog="0.03 0.05 0.1 1" />
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.05 0.09 0.18" rgb2="0.005 0.008 0.02" mark="random" markrgb="0.9 0.95 1" random="0.002" width="1024" height="6144" />
    <texture type="2d" name="floor" file="arena/floor.png" />
    <texture type="cube" name="crate" file="arena/crate.png" />
    <texture type="cube" name="concrete" file="arena/concrete.png" />
    <texture type="2d" name="concrete2d" file="arena/concrete.png" />
    <texture type="2d" name="hazard" file="arena/hazard.png" />
    <texture type="2d" name="barrel" file="arena/barrel.png" />
    <material name="floor" texture="floor" texuniform="true" texrepeat="0.5 0.5" reflectance="0.18" specular="0.5" shininess="0.6" />
    <material name="crate" texture="crate" specular="0.15" shininess="0.2" />
    <material name="concrete" texture="concrete" texuniform="true" texrepeat="1.6 1.6" specular="0.15" shininess="0.2" />
    <material name="slab" texture="concrete2d" specular="0.15" shininess="0.2" />
    <material name="wall" texture="concrete2d" rgba="0.45 0.5 0.62 1" specular="0.1" />
    <material name="hazard" texture="hazard" specular="0.3" shininess="0.4" />
    <material name="barrel" texture="barrel" specular="0.8" shininess="0.7" />
    <material name="neon_cyan" rgba="{CYAN}" emission="1" />
    <material name="neon_amber" rgba="{AMBER}" emission="1" />
    <material name="goal" rgba="{GREEN}" emission="1" />
    {chr(10).join(MESHES.values())}
  </asset>
  <worldbody>
    <light name="key" pos="-4 -5 8" dir="0.45 0.55 -0.9" directional="true" diffuse="0.62 0.64 0.72" specular="0.4 0.4 0.45" castshadow="true" />
    <light name="rim" pos="5 4 5" dir="-0.6 -0.5 -0.6" directional="true" diffuse="0.12 0.2 0.32" specular="0.2 0.3 0.4" castshadow="false" />
    <geom name="floor" friction="0.5 0.005 0.0001" size="0 0 0.05" type="plane" material="floor" group="2" />
{chr(10).join(w)}
{chr(10).join(pool)}
    <body name="goal" pos="3 0 0" mocap="true">
      <light name="goal" pos="0 0 0.9" dir="0 0 -1" diffuse="0.1 0.95 0.4" specular="0 0.3 0.1" attenuation="1 0.2 0.8" cutoff="90" exponent="0" castshadow="false" />
      <geom {fx} type="cylinder" pos="0 0 0.8" size="0.03 0.8" material="goal" />
      <geom {fx} type="ellipsoid" pos="0 0 1.35" size="0.11 0.11 0.2" material="goal" />
      <geom {beam} type="cylinder" pos="0 0 1.6" size="0.17 1.6" rgba="0.05 1 0.35 0.13" />
      {rings}
    </body>
{legacy}
  </worldbody>
</mujoco>
"""
    open(os.path.join(A, "scene_arena.xml"), "w").write(xml)


if __name__ == "__main__":
    textures()
    robot()
    scene()
