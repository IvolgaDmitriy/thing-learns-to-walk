# SPDX-License-Identifier: MIT
"""Generate and inspect a procedural, purely kinematic right-hand dance."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import mujoco
import numpy as np

from thing_learns_to_walk.dance.kinematics import PHRASES, DanceConfig, generate_reference


def _draw_support(scene, points, com):
    """Show the contact triangle and the world-vertical COM projection."""
    vertices = points.copy()
    vertices[:, 2] = 0.0015
    for a, b in ((0, 1), (1, 2), (2, 0)):
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).ravel(),
            np.array([0.15, 0.95, 0.9, 1]),
        )
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0007, vertices[a], vertices[b])
        scene.ngeom += 1
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([0.003, 0, 0]),
        np.r_[com[:2], 0.003],
        np.eye(3).ravel(),
        np.array([1, 0.85, 0.1, 1]),
    )
    scene.ngeom += 1


def render_video(model, reference, output, *, fps=25, width=640, height=480):
    """Two fixed cameras. Rendering never advances physics."""
    executable = shutil.which("ffmpeg")
    if executable is None:
        raise RuntimeError("Video rendering requires ffmpeg on PATH")
    duration = float(reference["time_s"][-1])
    source_fps = int(reference["fps"])
    stage = int(reference.get("stage", 1))
    show_support = stage == 2
    if source_fps % fps:
        raise ValueError("reference fps must be divisible by video fps")
    data = mujoco.MjData(model)
    options = mujoco.MjvOption()
    options.geomgroup[3] = False
    # Color the two gestures and three supports without changing collision data.
    for g in range(model.ngeom):
        name = model.body(model.geom_bodyid[g]).name or ""
        if model.geom_group[g] == 1:
            model.geom_matid[g] = -1
            model.geom_rgba[g] = (0.61, 0.66, 0.72, 1)
            if "finger2" in name or "finger4" in name:
                model.geom_rgba[g] = (1.0, 0.49, 0.22, 1)
            elif "tip_sensor" in name:
                model.geom_rgba[g] = (0.22, 0.75, 0.66, 1)
    cameras = []
    for azimuth, elevation in ((0, -18), (135, -24)):
        camera = mujoco.MjvCamera()
        camera.lookat[:] = (0.04, 0, 0.085)
        camera.distance = 0.43
        camera.azimuth, camera.elevation = azimuth, elevation
        cameras.append(camera)
    top_camera = mujoco.MjvCamera()
    top_camera.lookat[:] = (0.035, 0.015, 0)
    top_camera.distance = 0.30
    top_camera.azimuth, top_camera.elevation = 90, -90
    top_options = mujoco.MjvOption()
    top_options.geomgroup[1:] = False
    title = "PEACOCK DISPLAY | Kinematic WujiHand 2" if stage == 2 else "STAGE 1 | Kinematic WujiHand 2"
    filters = [
        f"drawtext=text='{title}':x=20:y=16:fontsize=21:fontcolor=white:box=1:boxcolor=black@0.6",
        "drawtext=text='Supports - thumb / middle / little   Gestures - index / ring':x=20:y=h-32:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.6",
    ]
    if show_support:
        filters.extend(
            [
                "drawtext=text='Yellow - COM projection / Cyan - support polygon':x=20:y=46:fontsize=17:fontcolor=white:box=1:boxcolor=black@0.6",
                "drawtext=text='TOP VIEW':x=w-220:y=h-220:fontsize=17:fontcolor=white:box=1:boxcolor=black@0.6",
            ]
        )
    phrases = reference.get("phrase_names", PHRASES)
    for i, phrase in enumerate(phrases):
        filters.append(
            f"drawtext=text='{phrase}':x=w-230:y=18:fontsize=21:fontcolor=white:box=1:boxcolor=black@0.6:"
            f"enable='gte(t,{i * duration / len(phrases)})*lt(t,{(i + 1) * duration / len(phrases)})'"
        )
    command = [
        executable,
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{2 * width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-vf",
        ",".join(filters),
        "-c:v",
        "libx264",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    with (
        mujoco.Renderer(model, width=width, height=height) as renderer,
        subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE) as process,
    ):
        try:
            for frame in range(0, len(reference["qpos"]) - 1, source_fps // fps):
                data.qpos[:] = reference["qpos"][frame]
                mujoco.mj_forward(model, data)
                views = []
                for camera in cameras:
                    renderer.update_scene(data, camera=camera, scene_option=options)
                    if show_support:
                        _draw_support(
                            renderer.scene, reference["support_surface_w"][frame], reference["com_pos_w"][frame]
                        )
                    views.append(renderer.render().copy())
                combined = np.concatenate(views, axis=1)
                if show_support:
                    renderer.update_scene(data, camera=top_camera, scene_option=top_options)
                    _draw_support(renderer.scene, reference["support_surface_w"][frame], reference["com_pos_w"][frame])
                    inset = renderer.render()[::3, ::3].copy()
                    inset[:2] = inset[-2:] = (100, 150, 160)
                    inset[:, :2] = inset[:, -2:] = (100, 150, 160)
                    combined[
                        height - inset.shape[0] - 35 : height - 35, 2 * width - inset.shape[1] - 14 : 2 * width - 14
                    ] = inset
                process.stdin.write(combined.tobytes())
        finally:
            process.stdin.close()
        errors = process.stderr.read().decode()
        if process.wait():
            raise RuntimeError(f"ffmpeg failed: {errors}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("logs/dance/kinematic"))
    parser.add_argument("--duration", type=float, default=24)
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--amplitude", type=float, default=1.0)
    parser.add_argument("--root-height", type=float, default=0.085)
    parser.add_argument(
        "--stage",
        type=int,
        choices=(1, 2),
        default=2,
        help="Stage 2 (default) is the continuous 48-beat display; stage 1 is legacy",
    )
    parser.add_argument("--video", action="store_true", help="Render a two-camera MP4; requires ffmpeg")
    parser.add_argument("--video-fps", type=int, default=25)
    args = parser.parse_args()
    cfg = DanceConfig(
        duration=args.duration, fps=args.fps, amplitude=args.amplitude, root_height=args.root_height, stage=args.stage
    )
    try:
        cfg.validate()
        if args.video and (args.video_fps < 1 or cfg.fps % args.video_fps):
            raise ValueError("--video-fps must be positive and divide --fps")
    except ValueError as exc:
        parser.error(str(exc))
    model, reference, report = generate_reference(cfg)
    args.output.mkdir(parents=True, exist_ok=True)
    motion_file = args.output / "reference.npz"
    np.savez_compressed(motion_file, **reference)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=False)
    report["provenance"] = {
        "code_revision": revision.stdout.strip() if revision.returncode == 0 else None,
        "working_tree_dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
        "seed": None,
        "generation": "deterministic, no sampling",
        "checkpoint": None,
        "mujoco_version": mujoco.__version__,
        "reference_sha256": hashlib.sha256(motion_file.read_bytes()).hexdigest(),
        "generator_sha256": hashlib.sha256(
            (Path(__file__).parents[1] / "dance/kinematics.py").read_bytes()
        ).hexdigest(),
        "choreography_sha256": hashlib.sha256(
            (Path(__file__).parents[1] / "dance/choreography.py").read_bytes()
        ).hexdigest(),
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if args.video:
        render_video(model, reference, args.output / "preview.mp4", fps=args.video_fps)
    print(f"Saved reference to {motion_file}")


if __name__ == "__main__":
    main()
