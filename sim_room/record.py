"""Drive the virtual thermal camera along a trajectory and record it as a dataset-style sequence.

  python sim_room/record.py --traj circle                    # one trajectory of room.yaml
  python sim_room/record.py --traj all
  python sim_room/record.py --traj circle --preview          # 6 views in a few seconds, nothing recorded
  python sim_room/record.py --room 02_toi                    # sim_room/rooms/02_toi.yaml -> ~/datasets/sim_dataset/02_toi_a, _b
  python sim_room/record.py --room all [--skip_done] [--preview]
  python sim_room/record.py --random 80 --frames 60 --root ~/datasets/sim_room_train    # training rooms

Output <root>/<name>/: Thermal/*.png (16-bit), Depth_T/*.npy (m), cam_T.txt, poses_T.txt, scene.json,
video.webm (thermal | exact depth; opens in Chrome), map.png (room from above + ground truth path)
"""
import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "ros2_ws/src/thermal_depth_sim")]
import thermal_room as tr  # noqa: E402
from thermal_depth_sim import core  # noqa: E402

OPTICAL_TO_BODY = np.linalg.inv(core.BODY_FROM_OPTICAL)


def views(raw, z):
    """8-bit thermal and coloured depth (dark = near, bright = far), for people to look at."""
    d = (np.clip((z - .5) / 8.5, 0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(core.to_u8_percentile(raw.astype(np.float32)), cv2.COLOR_GRAY2BGR), cv2.applyColorMap(d, cv2.COLORMAP_INFERNO)


def draw_map(path, scene, poses, title):
    """Room from above with the ground-truth path (green) and the viewing direction."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle
    X, Y, _ = scene.size
    fig, ax = plt.subplots(figsize=(8, 8 * Y / X + 1.0))
    ax.add_patch(Rectangle((-X / 2, -Y / 2), X, Y, fc="#f4f4f1", ec="#333333", lw=2.5))
    col = {"hot": "#e6550d", "person": "#c0392b", "metal": "#7f8c8d", "sheet": "#d8d2c4", "plain": "#95a5a6", "checker": "#5b7fa6"}
    for b in sorted(scene.boxes, key=lambda b: b["c"][2]):
        if b["c"][2] > 2.3 and b["kind"] != "plain":
            continue                                              # lamps and beams hang above the robot
        q = np.array([[i, j, 0] for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) * b["size"] / 2 @ np.asarray(b["R"]).T + b["c"]
        ax.add_patch(Polygon(q[:, :2], fc=col.get(b["kind"], "#c89f6c"), ec="#55555588", lw=.6))
    P = poses[:, :3, 3]
    ax.plot(P[:, 0], P[:, 1], color="#12b33a", lw=1.5)
    k = np.linspace(0, len(P) - 1, 16).astype(int)
    ax.quiver(P[k, 0], P[k, 1], poses[k, 0, 2], poses[k, 1, 2], color="#1f4e79", width=.004, scale=22)
    ax.plot(*P[0, :2], "ko", ms=8)
    ax.set(title=title, xlabel="x (m)", ylabel="y (m)", xlim=(-X / 2 - .2, X / 2 + .2), ylim=(-Y / 2 - .2, Y / 2 + .2), aspect="equal")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def write_sequence(out, scene, cam, poses, video=True):
    out = Path(out)
    if out.exists():
        if not (out / "scene.json").is_file():
            sys.exit(f"{out} exists and was not made by this script: not overwriting")
        shutil.rmtree(out)
    (out / "Thermal").mkdir(parents=True)
    (out / "Depth_T").mkdir()
    frozen, t0 = 0, time.time()
    vw = cv2.VideoWriter(str(out / "video.webm"), cv2.VideoWriter_fourcc(*"VP80"), cam.fps, (2 * cam.hw[1], cam.hw[0])) if video else None
    with ThreadPoolExecutor(4) as io:
        for k, T in enumerate(poses):
            raw, fr = cam.shoot(scene, T, poses[k - 1] if k else None)
            frozen += fr
            io.submit(cv2.imwrite, str(out / "Thermal" / f"{k + 1}.png"), raw)
            z = cam.depth(scene, T)
            io.submit(np.save, out / "Depth_T" / f"{k + 1}.npy", z)
            if vw:
                vw.write(np.hstack(views(raw, z)))
            if (k + 1) % 200 == 0:
                print(f"  {k + 1}/{len(poses)} frames, {(time.time() - t0) / (k + 1) * 1000:.0f} ms/frame", flush=True)
    if vw:
        vw.release()
    np.savetxt(out / "cam_T.txt", cam.K * 0.5)                    # the dataset stores K * 0.5
    # dataset convention: VICON body poses, row k belongs to frame k+1 (pose_offset = 1)
    np.savetxt(out / "poses_T.txt", [(T @ OPTICAL_TO_BODY)[:3, :4].reshape(-1) for T in poses[1:]])
    boxes = [{"c": b["c"].tolist(), "size": b["size"].tolist(), "R": np.asarray(b["R"]).tolist(), "kind": b["kind"],
              "T": b["T"]} for b in scene.boxes]
    (out / "scene.json").write_text(json.dumps({"size": scene.size.tolist(), "boxes": boxes, "fps": cam.fps}))
    return frozen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "room.yaml"))
    ap.add_argument("--traj", default="circle", help="name in room.yaml, or 'all'")
    ap.add_argument("--room", default="", help="room(s) of sim_room/rooms/, comma separated, or 'all'")
    ap.add_argument("--skip_done", action="store_true", help="with --room: keep sequences that are already complete")
    ap.add_argument("--root", default="", help="default: ~/datasets/sim_room, or ~/datasets/sim_dataset with --room")
    ap.add_argument("--preview", action="store_true", help="only save 6 views (thermal + depth) to preview.jpg")
    ap.add_argument("--random", type=int, default=0, help="make N random training rooms instead")
    ap.add_argument("--style", type=int, default=1, help="with --random: 2 = more kinds of rooms + the camera fitted to real data; 3 = the same in larger rooms")
    ap.add_argument("--first_seed", type=int, default=1000)
    ap.add_argument("--frames", type=int, default=60)
    args = ap.parse_args()
    root = Path(args.root or ("~/datasets/sim_dataset" if args.room else "~/datasets/sim_room")).expanduser()

    if args.random:
        names = []
        for i in range(args.random):
            seed = args.first_seed + i
            r = np.random.default_rng(seed + 5)
            cam = tr.Camera(seed=seed, base_counts=r.uniform(5700, 6550), gain_counts_per_c=r.uniform(18, 60),
                            netd_mk=r.uniform(25, 80), blur_px=r.uniform(.7, 1.6), fixed_pattern_mk=r.uniform(5, 50),
                            vignette_mk=r.uniform(0, 400), hfov_deg=68.5, motion_blur=bool(r.uniform() < .33))
            if args.style >= 2:                         # sensor values around camera.yaml, which fits the real sequences
                fps = float(r.choice([15, 30]))
                cam = tr.Camera(seed=seed, base_counts=r.uniform(5700, 6700), gain_counts_per_c=r.uniform(20, 60), fps=fps,
                                netd_mk=r.uniform(6, 35), slow_noise_mk=r.uniform(20, 80), slow_tau=r.uniform(15, 100),
                                fixed_pattern_mk=r.uniform(8, 45), stripe=r.uniform(0, 1), blur_px=r.uniform(1.0, 2.0),
                                vignette_mk=r.uniform(0, 350), motion_blur=bool(r.uniform() < .5))
                big = args.style == 3
                scene = tr.random_scene2(seed, big)
                names.append(f"sim_{seed}")
                if (root / names[-1] / "poses_T.txt").is_file():
                    continue
                poses = tr.random_trajectory(scene, seed, args.frames, cam.K, cam.hw, fps=fps, good=float(r.choice([2.4, 3.4, 4.4] if big else [1.6, 2.4])),
                                             far=4.5 if big else 2.5)
                write_sequence(root / names[-1], scene, cam, poses, video=False)
                print(names[-1], len(scene.boxes), "boxes", flush=True)
                continue
            scene = tr.random_scene(seed)
            names.append(f"sim_{seed}")
            write_sequence(root / names[-1], scene, cam, tr.random_trajectory(scene, seed, args.frames, cam.K, cam.hw), video=False)
            print(names[-1], len(scene.boxes), "boxes", flush=True)
        return

    if args.room:
        names = [p.stem for p in sorted((HERE / "rooms").glob("*.yaml"))] if args.room == "all" else args.room.split(",")
        for n in names:
            cfg = yaml.safe_load(open(HERE / "rooms" / f"{n}.yaml"))
            cfg["camera"] = {**yaml.safe_load(open(HERE / "camera.yaml")), **(cfg.get("camera") or {})}
            for t in cfg["trajectories"]:
                run(cfg, t, f"{n}_{t}", root, args, low=.03)
        return
    cfg = yaml.safe_load(open(args.config))
    for name in (cfg["trajectories"] if args.traj == "all" else [args.traj]):
        run(cfg, name, name, root, args)


def run(cfg, traj, name, root, args, low=.75):
    """low: objects higher than this block the robot."""
    scene = tr.scene_from_config(cfg)
    cam = tr.Camera(seed=1, **cfg["camera"])
    poses = tr.trajectory(cfg["trajectories"][traj], cam.fps)
    if args.skip_done and (root / name / "map.png").is_file() and len(list((root / name / "Thermal").glob("*.png"))) == len(poses):
        print(f"{name}: already recorded", flush=True)
        return
    hit = [k for k, T in enumerate(poses) if not scene.free(T[0, 3], T[1, 3], .2, zmin=low)]
    if hit:
        sys.exit(f"{name}: the camera would hit an object or a wall at frame {hit[0]} {poses[hit[0]][:2, 3].round(2)}; "
                 f"change the trajectory or the objects")
    L = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1).sum()
    print(f"{name}: {len(poses)} frames, {L:.1f} m, {len(scene.boxes)} boxes", flush=True)
    title = f"{name}: {L:.0f} m, {len(poses)} frame"
    if args.preview:
        cols, far = [], []
        for k in np.linspace(1, len(poses) - 1, 6).astype(int):
            raw, _ = cam.shoot(scene, poses[k], poses[k - 1])
            z = cam.depth(scene, poses[k])
            far.append((z > 10).mean())
            cols.append(np.vstack(views(raw, z)))
            sp = np.percentile(raw, [1, 99])
            print(f"   frame {k + 1}: level {raw.mean():.0f}, contrast {sp[1] - sp[0]:.0f}, median depth {np.median(z):.1f} m, >10 m {far[-1]:.0%}")
        root.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(root / f"preview_{name}.jpg"), np.hstack(cols))
        draw_map(root / f"preview_{name}_map.png", scene, poses, title)
        print("->", root / f"preview_{name}.jpg", flush=True)
        return
    fr = write_sequence(root / name, scene, cam, poses)
    draw_map(root / name / "map.png", scene, poses, title)
    print(f"-> {root / name}" + (f"  ({fr} frames frozen by the shutter)" if fr else ""), flush=True)


if __name__ == "__main__":
    main()
