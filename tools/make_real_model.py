"""Build custom_env/assets/scene_real.xml: the morph model with contact and mass
settings closer to the real robot.

Why: the converted model collides each link through the convex hull of its mesh,
so the curved claw links (arm1, arm3, arm5) touch the floor as solid blocks up to
12x their real volume. Every geom also used MuJoCo's default friction 1.0, which
is high for 3D-printed plastic, with the soft pyramidal friction cone that lets
loaded contacts creep. This script

* keeps the original meshes for looks only (no contacts) and adds collision
  geoms made of convex pieces from a CoACD decomposition
  (custom_env/assets/collision/<mesh>_<i>.stl, made by tools/decompose_meshes.py);
* sets the sliding friction of the robot and the ground to FRICTION and uses an
  elliptic friction cone with a high impratio, so friction behaves like dry
  friction instead of a soft spring;
* adds servo gear friction (frictionloss) on every joint;
* optionally scales every link mass and inertia so that the robot weighs
  TOTAL_MASS kg (None keeps the CAD masses, 7.0 kg).

Run from the repository root:  python tools/make_real_model.py [total_mass_kg]
"""
import glob
import os
import re
import sys

import mujoco

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "custom_env", "assets")
SRC = os.path.join(ASSETS, "mjmodel_morph.xml")
DST = os.path.join(ASSETS, "mjmodel_real.xml")
SCENE_SRC = os.path.join(ASSETS, "scene_morph.xml")
SCENE_DST = os.path.join(ASSETS, "scene_real.xml")

FRICTION = 0.5          # PLA/ABS on a wooden or tiled floor is roughly 0.3-0.5
JOINT_FRICTION = 0.05   # N m, servo gear friction (a guess until measured)
TOTAL_MASS = float(sys.argv[1]) if len(sys.argv) > 1 else None


def main():
    xml = open(SRC).read()
    meshes = ["part_1", "arm5", "arm4", "arm3", "arm2", "arm1"]
    pieces = {m: sorted(glob.glob(os.path.join(ASSETS, "collision", f"{m}_*.stl")),
                        key=lambda p: int(re.search(r"_(\d+)\.stl$", p).group(1))) for m in meshes}
    assert all(pieces.values()), "run tools/decompose_meshes.py first"

    # collision meshes next to the visual ones
    assets = "".join(f'\n    <mesh name="{m}_c{i}" file="collision/{os.path.basename(p)}" />'
                     for m in meshes for i, p in enumerate(pieces[m]))
    xml = xml.replace('<mesh name="arm1" file="arm1.stl" />',
                      '<mesh name="arm1" file="arm1.stl" />' + assets, 1)

    # every visual mesh geom: no contacts; a sibling geom per convex piece does the contacts
    def repl(mt):
        indent, attrs, mesh = mt.group(1), mt.group(2), mt.group(3)
        pose = " ".join(re.findall(r'(?:pos|quat)="[^"]*"', attrs))
        col = "".join(f'\n{indent}<geom {pose} type="mesh" mesh="{mesh}_c{i}" class="collision" />'
                      for i in range(len(pieces[mesh])))
        return f'{indent}<geom{attrs}mesh="{mesh}" class="visual" />' + col
    xml = re.sub(r'(?m)^([ \t]*)<geom( [^>]*?type="mesh" [^>]*?)mesh="(\w+)" />', repl, xml)

    defaults = (f'<default>\n    <default class="visual"><geom contype="0" conaffinity="0" group="0" /></default>\n'
                f'    <default class="collision"><geom group="3" friction="{FRICTION} 0.005 0.0001" rgba="1 0 0 0.3" /></default>\n')
    xml = xml.replace("<default>\n", defaults, 1)
    xml = re.sub(r'<joint armature="([^"]*)" damping="([^"]*)" />',
                 rf'<joint armature="\1" damping="\2" frictionloss="{JOINT_FRICTION}" />', xml, 1)

    if TOTAL_MASS:
        m0 = mujoco.MjModel.from_xml_path(SCENE_SRC)
        k = TOTAL_MASS / sum(m0.body_mass[1:22])

        def scale(mt):
            mass = float(mt.group(1)) * k
            di = " ".join(f"{float(x) * k:.6g}" for x in mt.group(2).split())
            return f'mass="{mass:.6g}" diaginertia="{di}"'
        xml = re.sub(r'mass="([^"]*)" diaginertia="([^"]*)"', scale, xml)

    open(DST, "w").write(xml)
    scene = open(SCENE_SRC).read().replace('file="mjmodel_morph.xml"', 'file="mjmodel_real.xml"')
    scene = re.sub(r'<option ([^/]*)/>', r'<option \1cone="elliptic" impratio="10" />', scene, 1)
    scene = scene.replace('<geom name="floor" ', f'<geom name="floor" friction="{FRICTION} 0.005 0.0001" ', 1)
    open(SCENE_DST, "w").write(scene)

    m = mujoco.MjModel.from_xml_path(SCENE_DST)
    print(f"{DST}: {m.ngeom} geoms, robot mass {sum(m.body_mass[1:22]):.2f} kg, "
          f"friction {FRICTION}, joint friction {JOINT_FRICTION} N m")


if __name__ == "__main__":
    main()
