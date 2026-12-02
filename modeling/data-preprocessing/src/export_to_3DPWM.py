"""
Convert AllTracker tracks (saved by demo.py) into the per-frame dataset layout
used by the 3DPWM baseline (the same layout as gs-particle-dynamics):

    <out_dir>/<scenario>/train/<scene>/gs/<frame>/params_coarse.npz
    <out_dir>/<scenario>/test/<scene>  -> symlink to the train scene (fit-check)

Each params_coarse.npz holds one frame and contains only means3D:
    means3D  (1, N, 2) or (1, N, 3)  normalized x, y; z is zero when present

The baseline uses frame-to-frame displacements rather than velocities, so dt
is not required. Object assignments and robot action conditioning are not
part of the model input.

Run after alltracker is done (no GPU needed)
"""

import argparse
import os
import numpy as np
import yaml

def load_config():
    with open('../config.yaml', 'r') as file:
        config = yaml.safe_load(file)
        tracks_dir = config["tracks_dir"]
        cleaned_tracks_dir = config["cleaned_tracks_dir"]

        return tracks_dir, cleaned_tracks_dir

def load_tracks(tracks):
    data = np.load(tracks)

    trajs = data["trajs"]
    conf = data["visconfs"]
    H = data["H"]
    W = data["W"]

    return trajs, conf, H, W


def filter_tracks(trajectories, confidence, conf_thr):
    keep = (
        (confidence[..., 1] > conf_thr).all(axis=0)
        & np.isfinite(trajectories).all(axis=(0, 2))
    )
    if not keep.any():
        raise ValueError(
            f"No tracks passed confidence threshold {conf_thr} "
            "and finite-coordinate  checks."
        )

    return trajectories[:, keep]

def export_to_3dpwm(trajectories_keep, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    for frame in range(trajectories_keep.shape[0]):
        means3D = trajectories_keep[frame][None, :, :]

        frame_dir = os.path.join(out_dir, f"gs/{frame:04d}")
        os.makedirs(frame_dir, exist_ok=True)

        np.savez(
            os.path.join(frame_dir, "params_coarse.npz"),
            means3D=means3D,
        )
    
    print(f"tracks saved to {out_dir}")

def main(args):
    tracks_dir, cleaned_tracks_dir = load_config()

    scenes = [scene for scene in os.listdir(tracks_dir) if os.path.isfile(os.path.join(tracks_dir, scene))]

    for scene in scenes:
        print(f"Processing scene {scene}...")
        trajectories, confidence, Height, Width = load_tracks(os.path.join(tracks_dir, scene))
        trajectories_keep = filter_tracks(trajectories, confidence, args.conf_thr)

        print(f"kept {trajectories_keep.shape[1]}/{trajectories.shape[1]} tracks (conf_thr={args.conf_thr}) from {scene}.")
        export_to_3dpwm(trajectories_keep, os.path.join(cleaned_tracks_dir, scene))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="graphite")
    p.add_argument("--conf_thr", type=float, default=0.0)
    p.add_argument("--scaling", type=float, default=10.0, help="pointcloud.scaling in the config")
    main(p.parse_args()) 