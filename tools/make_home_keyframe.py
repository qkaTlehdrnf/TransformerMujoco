"""Regenerate the "home" keyframe of a XiaoTian model.

The Onshape export places the robot in mid-air in a pose it cannot hold, so the
robot used to drop and shake at the start of every episode. This script lets the
robot fall with zero motor torque until it comes to rest, then writes that
resting state into the model as <key name="home">. XiaoTianEnv resets to it.

Usage:
    python tools/make_home_keyframe.py custom_env/assets/scene.xml custom_env/assets/mjmodel.xml
Run it again whenever the model (meshes, masses, joints) changes.
"""
import re
import sys

import mujoco
import numpy as np


def settle(scene_xml, seconds=10.0):
    model = mujoco.MjModel.from_xml_path(scene_xml)
    data = mujoco.MjData(model)
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
    print("max |qvel| after settling:", np.abs(data.qvel).max())
    qpos = data.qpos.copy()
    qpos[:2] = 0.0  # start at the origin in x/y
    return qpos


def write_key(model_xml, qpos):
    text = open(model_xml).read()
    text = re.sub(r"\s*<keyframe>.*?</keyframe>", "", text, flags=re.S)
    values = " ".join(f"{v:.6g}" for v in qpos)
    key = f'  <keyframe>\n    <key name="home" qpos="{values}" />\n  </keyframe>\n'
    text = text.replace("</mujoco>", key + "</mujoco>")
    open(model_xml, "w").write(text)


if __name__ == "__main__":
    scene, model_file = sys.argv[1], sys.argv[2]
    write_key(model_file, settle(scene))
    print("wrote <key name=\"home\"> to", model_file)
