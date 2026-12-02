"""
Visualize a gs-particle-dynamics rollout against the AllTracker ground truth.

Reads params_gt.npz (true positions) and params.npz (predicted positions) from a
rollout scene folder, plus export_meta.json from export_to_gs.py, and writes:

    error_over_time.png   mean error per frame vs. two do-nothing baselines
    displacement.png      true vs. predicted displacement arrows (magnified)
    error_map.png         final-frame error per point
    overlay.mp4           true (green) and predicted (red) points on the SEM frames
    summary.json          the numbers behind the plots

Example (cvpr26 env, no GPU needed):

    python viz_rollout.py \
        --rollout_dir rollouts/graphite/<run name>/<scene> \
        --meta /nfs/hpc/share/gwinnmi/graphite_data/processed/graphite/train/ss001_054-057/export_meta.json \
        --video /nfs/hpc/share/gwinnmi/graphite_data/ss001_054-057.mp4
"""
import argparse
import glob
import json
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def find_rollout_dir(path):
    if os.path.isfile(os.path.join(path, "params.npz")):
        return path
    hits = glob.glob(os.path.join(path, "**", "params.npz"), recursive=True)
    if len(hits) != 1:
        raise SystemExit(f"Expected one params.npz under {path}, found {len(hits)}.")
    return os.path.dirname(hits[0])


def load_frames(video, n, size_wh):
    """First n frames of the video, grayscale, resized like demo.py did."""
    if not video:
        return None
    cap = cv2.VideoCapture(video)
    frames = []
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        frames.append(cv2.resize(f, size_wh, interpolation=cv2.INTER_AREA))
    cap.release()
    if not frames:
        print(f"warning: could not read {video}; plotting without background")
        return None
    return frames


def main(a):
    rdir = find_rollout_dir(a.rollout_dir)
    out = a.out_dir or os.path.join(rdir, "viz")
    os.makedirs(out, exist_ok=True)

    gt_file, pred_file = np.load(os.path.join(rdir, "params_gt.npz")), np.load(os.path.join(rdir, "params.npz"))
    print("params_gt.npz:", {k: gt_file[k].shape for k in gt_file.files})
    print("params.npz:   ", {k: pred_file[k].shape for k in pred_file.files})
    gt = gt_file["means3D"][..., :2].astype(np.float64)    # (T, N, 2) normalized, unscaled
    pred = pred_file["means3D"][..., :2].astype(np.float64)
    if pred.ndim == 4:                                     # drop a leading batch dim if present
        pred = pred[0]
    T, N = gt.shape[:2]
    if pred.shape[1] != N:
        raise SystemExit(f"Point count differs: gt {N}, pred {pred.shape[1]}.")

    # Align in time: predictions cover the last P frames of the sequence.
    P = pred.shape[0]
    if P > T:
        raise SystemExit(f"Prediction has more frames ({P}) than ground truth ({T}).")
    offset = T - P
    print(f"{T} gt frames, {P} pred frames -> predictions aligned to frames {offset}..{T - 1}")

    # Undo the loader's scaling if predictions were saved scaled. Decide from the
    # first predicted frame only: later frames may have diverged and would bias this.
    print(f"first predicted frame range: pred {np.nanmin(pred[0]):.4f} to {np.nanmax(pred[0]):.4f}, "
          f"gt {gt[offset].min():.4f} to {gt[offset].max():.4f}")
    if a.pred_scaled == "auto":
        err_raw = np.nanmean(np.abs(pred[0] - gt[offset]))
        err_scaled = np.nanmean(np.abs(pred[0] / a.scaling - gt[offset]))
        is_scaled = err_scaled < err_raw
    else:
        is_scaled = a.pred_scaled == "yes"
    if is_scaled:
        pred = pred / a.scaling
        print(f"treating predictions as scaled by {a.scaling}; dividing")
    else:
        print("treating predictions as unscaled")

    # Back to pixels of the resized video frame.
    meta = json.load(open(a.meta))
    norm = meta["normalization_divisor_px"]
    H, W = meta["resized_frame_hw"]

    def to_px(xy):
        px = xy * norm
        if meta.get("flip_y"):
            px[..., 1] = H - px[..., 1]
        return px

    gt_px = to_px(gt)
    full = gt_px.copy()
    full[offset:] = to_px(pred)                       # inputs come from gt, the rest predicted

    first = max(a.input_frames, offset)                # first frame the model actually predicted
    last_in = first - 1
    t_pred = np.arange(first, T)

    def mean_err(x):
        return np.linalg.norm(x[first:] - gt_px[first:], axis=-1).mean(axis=1)

    still = np.repeat(gt_px[last_in:last_in + 1], T, axis=0)
    vel = gt_px[last_in] - gt_px[last_in - 1]
    const_vel = gt_px[last_in] + (np.arange(T) - last_in)[:, None, None] * vel
    e_model, e_still, e_vel = mean_err(full), mean_err(still), mean_err(const_vel)

    true_disp = np.linalg.norm(gt_px[-1] - gt_px[last_in], axis=-1)
    finite = np.isfinite(full).all(axis=-1)
    if not finite.all():
        print(f"warning: {int((~finite).sum())} predicted positions are NaN/inf")
    summary = {
        "first_10_predicted_frames_error_px": {
            "frames": [int(t) for t in t_pred[:10]],
            "model": [float(e) for e in e_model[:10]],
            "no_motion": [float(e) for e in e_still[:10]],
            "constant_velocity": [float(e) for e in e_vel[:10]],
        },
        "nonfinite_predictions": int((~finite).sum()),
        "frames": T, "points": N, "predicted_frames": int(T - first),
        "seconds_per_frame": meta.get("seconds_per_frame"),
        "mean_error_px": {"model": float(e_model.mean()), "no_motion": float(e_still.mean()),
                           "constant_velocity": float(e_vel.mean())},
        "final_error_px": {"model": float(e_model[-1]), "no_motion": float(e_still[-1]),
                           "constant_velocity": float(e_vel[-1])},
        "true_total_displacement_px": {"mean": float(true_disp.mean()),
                                        "p95": float(np.percentile(true_disp, 95))},
    }
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    frames = load_frames(a.video, T, (W, H))
    bg = frames[0] if frames else None

    # 1. Error over time
    x = t_pred * (meta.get("seconds_per_frame") or 1)
    xlabel = "time (s)" if meta.get("seconds_per_frame") else "frame"
    plt.figure(figsize=(8, 4.5))
    plt.plot(x, e_model, label="model", lw=2)
    plt.plot(x, e_still, "--", label="baseline: no motion")
    plt.plot(x, e_vel, ":", label="baseline: constant velocity")
    if np.nanmax(e_model) > 100 * max(e_still.max(), e_vel.max(), 1e-9):
        plt.yscale("log")  # model diverged; log scale keeps the baselines visible
    plt.xlabel(xlabel); plt.ylabel("mean position error (px, resized frame)")
    plt.title("Rollout error vs. baselines"); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(out, "error_over_time.png"), dpi=150); plt.close()

    # 2. Displacement arrows, magnified
    d_true = gt_px[-1] - gt_px[last_in]
    d_pred = full[-1] - full[last_in]
    p95 = np.percentile(np.linalg.norm(d_true, axis=-1), 95)
    mag = a.arrow_scale or (0.04 * W / p95 if p95 > 0 else 1.0)
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    for ax, d, title in zip(axes, [d_true, d_pred], ["AllTracker (ground truth)", "Model rollout"]):
        if bg is not None:
            ax.imshow(bg, cmap="gray")
        p = gt_px[last_in]
        ax.quiver(p[:, 0], p[:, 1], d[:, 0] * mag, d[:, 1] * mag, angles="xy",
                  scale_units="xy", scale=1, width=0.002, color="tab:red" if "Model" in title else "tab:green")
        ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_aspect("equal")
        ax.set_title(f"{title}: frame {last_in} -> {T - 1}, arrows x{mag:.0f}")
    plt.tight_layout(); plt.savefig(os.path.join(out, "displacement.png"), dpi=150); plt.close()

    # 3. Final-frame error map
    final_err = np.linalg.norm(full[-1] - gt_px[-1], axis=-1)
    plt.figure(figsize=(8, 7))
    if bg is not None:
        plt.imshow(bg, cmap="gray")
    final_err = np.where(np.isfinite(final_err), final_err, np.nan)
    sc = plt.scatter(gt_px[-1, :, 0], gt_px[-1, :, 1], c=final_err, s=8, cmap="magma",
                     norm=matplotlib.colors.LogNorm() if np.nanmax(final_err) > 1e3 else None)
    plt.colorbar(sc, label="final-frame error (px)")
    plt.xlim(0, W); plt.ylim(H, 0); plt.gca().set_aspect("equal")
    plt.title("Where the model is wrong at the last frame")
    plt.tight_layout(); plt.savefig(os.path.join(out, "error_map.png"), dpi=150); plt.close()

    # 4. Overlay video
    writer = cv2.VideoWriter(os.path.join(out, "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (W, H))
    for t in range(T):
        base = frames[min(t, len(frames) - 1)] if frames else np.zeros((H, W), np.uint8)
        img = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
        for (xg, yg), (xp, yp) in zip(gt_px[t], full[t]):
            cv2.circle(img, (int(round(xg)), int(round(yg))), 2, (0, 200, 0), -1)
            if t >= first and np.isfinite(xp) and np.isfinite(yp) and 0 <= xp < W and 0 <= yp < H:
                cv2.circle(img, (int(round(xp)), int(round(yp))), 2, (0, 0, 255), -1)
        label = f"frame {t}  " + ("predicted" if t >= first else "input (ground truth)")
        cv2.putText(img, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        writer.write(img)
    writer.release()
    print(f"wrote plots and overlay.mp4 to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rollout_dir", required=True, help="scene folder with params.npz, or any parent")
    p.add_argument("--meta", required=True, help="export_meta.json written by export_to_gs.py")
    p.add_argument("--video", default="", help="the mp4 AllTracker ran on, for backgrounds")
    p.add_argument("--out_dir", default="", help="default: <rollout_dir>/viz")
    p.add_argument("--scaling", type=float, default=10.0, help="pointcloud.scaling from the config")
    p.add_argument("--pred_scaled", choices=["auto", "yes", "no"], default="auto",
                   help="whether params.npz positions are multiplied by --scaling")
    p.add_argument("--input_frames", type=int, default=3, help="frames given to the model before predicting")
    p.add_argument("--arrow_scale", type=float, default=0, help="arrow magnification (0 = automatic)")
    p.add_argument("--fps", type=float, default=5)
    main(p.parse_args())