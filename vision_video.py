#!/usr/bin/env python
"""Film one vision run (vision_nav.py): chase camera, the robot's own view, and its map.

    python vision_video.py --walker walker.pth --seed 3 --out run.mp4 [--font NotoSansKR.ttf]

The run is simulated first and recorded; frames are then rendered in parallel.
The green line on the floor is the route the robot has planned at that moment.
"""
import argparse
import multiprocessing as mp
import os
import pickle
import subprocess
import tempfile

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, FPS = 1280, 720, 50
PANEL = 236


def record(args):
    import torch as tc
    import vision_nav as V
    tc.set_num_threads(1)
    env = V.make_env()
    walker = V.Walker(args.walker, env)
    stander = V.Walker(args.stander, env) if args.stander else None
    frames, state = [], {}

    def on_step(k, u, nav, track, info):
        if k % V.SEE_EVERY == 0:
            f = u.see()
            state.update(rgb=f["rgb"], depth=f["depth"], logodds=np.round(nav.eyes.logodds, 1).astype(np.float16),
                         path=None if nav.path is None else nav.path.astype(np.float32),
                         goal=None if nav.eyes.goal is None else np.array(nav.eyes.goal))
        frames.append(dict(state, qpos=u.data.qpos.copy(), xy=u.torso_pos[:2].copy(), believed=u.believed_pose(),
                           heading=u.heading, t=(k + 1) * u.dt))

    res = V.run(env, walker, args.seed, on_step=on_step, stander=stander)
    u = env.unwrapped
    m = u.model
    print(res)
    return dict(frames=frames, res=res, goal=u.goal_xy, body_pos=m.body_pos.copy(), body_quat=m.body_quat.copy(),
                xml=u.fullpath)


def smooth(x, width):
    k = np.exp(-0.5 * (np.arange(-3 * width, 3 * width + 1) / width) ** 2)
    pad = np.pad(x, (3 * width, 3 * width), mode="edge")
    return np.convolve(pad, k / k.sum(), mode="valid")


def bloom(img):
    a = img.astype(np.float32)
    small = Image.fromarray(img).resize((W // 4, H // 4), Image.BILINEAR)
    s = np.asarray(small, np.float32)
    glow = np.clip(s.max(-1, keepdims=True) - 165, 0, 90) / 90 * s
    glow = Image.fromarray(glow.astype(np.uint8))
    out = 0
    for r, w in ((2, .45), (8, .4)):
        out = out + w * np.asarray(glow.filter(ImageFilter.GaussianBlur(r)).resize((W, H), Image.BILINEAR), np.float32)
    return np.clip(a + out, 0, 255).astype(np.uint8)


def depth_colors(depth):
    x = np.clip(np.where(np.isfinite(depth), depth, 6) / 5, 0, 1)[..., None]
    stops = np.array([[255, 236, 140], [255, 120, 70], [150, 40, 130], [30, 20, 80], [8, 10, 30]], np.float32)
    i = np.minimum((x[..., 0] * 4).astype(int), 3)
    f = x * 4 - i[..., None]
    return (stops[i] * (1 - f) + stops[i + 1] * f).astype(np.uint8)


def map_image(fr, trail, size):
    from vision_nav import SPAN
    lo = fr["logodds"].astype(np.float32)
    im = np.zeros((*lo.shape, 3), np.uint8) + np.array([10, 14, 24], np.uint8)
    im[lo < -0.4] = (34, 48, 70)
    im[lo > 0.8] = (255, 150, 50)
    im = Image.fromarray(im.transpose(1, 0, 2)[::-1]).resize((2 * size, 2 * size), Image.NEAREST)
    d = ImageDraw.Draw(im)
    px = lambda p: ((p[0] + SPAN) / (2 * SPAN) * 2 * size, (SPAN - p[1]) / (2 * SPAN) * 2 * size)
    if len(trail) > 1:
        d.line([px(p) for p in trail], fill=(60, 210, 255), width=5)
    if fr["path"] is not None and fr["goal"] is not None:
        d.line([px(p) for p in fr["path"]], fill=(60, 255, 130), width=4)
    if fr["goal"] is not None:
        x, y = px(fr["goal"])
        d.ellipse([x - 10, y - 10, x + 10, y + 10], outline=(60, 255, 130), width=5)
    bx, by, h = fr["believed"]
    x, y = px((bx, by))
    tip = [px((bx + .42 * np.cos(h + a), by + .42 * np.sin(h + a))) for a in (0, 2.5, -2.5)]
    d.polygon(tip, fill=(255, 255, 255))
    return im.resize((size, size), Image.LANCZOS)


_ctx = {}


def init(rec_path, font):
    rec = pickle.load(open(rec_path, "rb"))
    m = mujoco.MjModel.from_xml_path(rec["xml"])
    m.body_pos[:], m.body_quat[:] = rec["body_pos"], rec["body_quat"]
    d = mujoco.MjData(m)
    d.mocap_pos[0] = (*rec["goal"], 0)
    fr = rec["frames"]
    xy = np.array([f["xy"] for f in fr])
    _ctx.update(rec=rec, m=m, d=d, r=mujoco.Renderer(m, H, W), xy=xy,
                cx=smooth(xy[:, 0], 12), cy=smooth(xy[:, 1], 12),
                az=smooth(np.unwrap([f["heading"] for f in fr]), 45),
                bel=np.array([f["believed"][:2] for f in fr]),
                font=[ImageFont.truetype(font, s) if font else ImageFont.load_default(s) for s in (20, 34)])


def add_route(scene, path):
    """Glowing line on the floor along the planned route."""
    if path is None or len(path) < 4:
        return
    p = np.stack([smooth(path[:, 0], 3), smooth(path[:, 1], 3)], 1)[6::4]
    for a, b in zip(p[:-1], p[1:]):
        if scene.ngeom >= scene.maxgeom:
            return
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                            np.array([0.1, 1, 0.45, 0.85], np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.012, np.array([*a, 0.012]), np.array([*b, 0.012]))
        g.emission = 1.0
        scene.ngeom += 1


def frame(i):
    c = _ctx
    fr, m, d, r = c["rec"]["frames"][i], c["m"], c["d"], c["r"]
    d.qpos[:] = fr["qpos"]
    mujoco.mj_forward(m, d)
    cam, opt = mujoco.MjvCamera(), mujoco.MjvOption()
    opt.geomgroup[:] = [1, 0, 1, 0, 1, 1]
    f = np.array([np.cos(c["az"][i]), np.sin(c["az"][i])])
    ease = np.clip(i / (1.6 * FPS), 0, 1)   # opens high above the yard and drops in behind the robot
    ease = ease * ease * (3 - 2 * ease)
    ctr = np.array([c["cx"][i], c["cy"][i]]) + 0.45 * f
    mid = (c["rec"]["goal"] + c["xy"][0]) / 2
    cam.lookat[:] = (*(ctr * ease + mid * (1 - ease)), 0.25)
    cam.distance = 2.5 * ease + 10.5 * (1 - ease)
    cam.azimuth = np.degrees(c["az"][i])
    cam.elevation = -30 * ease - 48 * (1 - ease)
    r.update_scene(d, cam, opt)
    off = fr["xy"] - np.array(fr["believed"][:2])   # the plan lives in the robot's drifting frame
    if fr["goal"] is not None and fr["path"] is not None:
        add_route(r.scene, fr["path"] + off)
    im = Image.fromarray(bloom(r.render()))
    draw = ImageDraw.Draw(im, "RGBA")
    small, big = c["font"]
    eye_h = PANEL * 100 // 160
    x = W - PANEL - 18
    panels = [("로봇 눈", Image.fromarray(fr["rgb"]).resize((PANEL, eye_h), Image.BICUBIC)),
              ("거리 (밝을수록 가까움)", Image.fromarray(depth_colors(fr["depth"])).resize((PANEL, eye_h), Image.BICUBIC)),
              ("로봇이 그린 지도", map_image(fr, c["bel"][:i + 1:5], PANEL))]
    y = 14
    for name, p in panels:
        draw.rectangle([x - 5, y - 3, x + PANEL + 4, y + 28 + p.height + 4], fill=(6, 12, 24, 205), outline=(40, 200, 255, 160))
        draw.text((x + 4, y), name, font=small, fill=(210, 240, 255, 255))
        im.paste(p, (x, y + 28))
        y += p.height + 40
    left = np.linalg.norm(c["rec"]["goal"] - fr["xy"])
    msg = "도착!" if i == len(c["xy"]) - 1 or left < 0.36 else ("목표 찾는 중" if fr["goal"] is None else f"목표까지 {left:.1f} m")
    draw.text((26, H - 84), msg, font=big, fill=(90, 255, 150, 255), stroke_width=2, stroke_fill=(0, 0, 0, 255))
    draw.text((28, H - 40), f"{fr['t']:.1f}초", font=small, fill=(220, 235, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0, 255))
    return np.asarray(im).tobytes()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--walker", required=True)
    p.add_argument("--stander")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="run.mp4")
    p.add_argument("--font")
    p.add_argument("--stills", type=int, default=0, help="only save this many frames as one contact sheet")
    p.add_argument("--procs", type=int, default=4)
    args = p.parse_args()
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "rec.pkl")
        with ctx.Pool(1) as pool:
            rec = pool.apply(record, (args,))
        pickle.dump(rec, open(path, "wb"))
        n = len(rec["frames"])
        with ctx.Pool(args.procs, init, (path, args.font)) as pool:
            if args.stills:
                ims = [Image.frombytes("RGB", (W, H), b).resize((W // 2, H // 2))
                       for b in pool.map(frame, np.linspace(0, n - 1, args.stills).astype(int).tolist())]
                sheet = Image.new("RGB", (W, H // 2 * ((len(ims) + 1) // 2)))
                for i, im in enumerate(ims):
                    sheet.paste(im, (i % 2 * W // 2, i // 2 * H // 2))
                sheet.save(args.out)
                return
            enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                                    "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
                                    "-movflags", "+faststart", args.out], stdin=subprocess.PIPE)
            last = b""
            for last in pool.imap(frame, range(n), chunksize=8):
                enc.stdin.write(last)
            for _ in range(FPS):   # hold the arrival
                enc.stdin.write(last)
            enc.stdin.close()
            enc.wait()


if __name__ == "__main__":
    main()
