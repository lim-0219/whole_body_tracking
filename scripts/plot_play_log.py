"""Plot per-joint position, velocity, and torque from play_log.npz, with jump-phase shading.

Produces three figures, each with 13 subplots (one per joint):
  - position: actual vs motion target vs PD setpoint
  - velocity: actual vs motion target
  - torque:   applied vs computed

Jump phase is detected from the motion target's base z: frames where z exceeds
(median + `--jump_threshold`) are shaded orange.

.. code-block:: bash

    python scripts/plot_play_log.py play_log.npz
    python scripts/plot_play_log.py play_log.npz --jump_threshold 0.05
"""

import argparse
import math
import numpy as np
import matplotlib.pyplot as plt


def detect_jump_mask(z: np.ndarray, threshold: float) -> np.ndarray:
    baseline = float(np.median(z))
    return z > (baseline + threshold)


def shade_spans(ax, mask: np.ndarray, t: np.ndarray, color: str, alpha: float, label: str | None = None):
    if not mask.any():
        return
    diff = np.diff(mask.astype(np.int8), prepend=0, append=0)
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    labeled = False
    for s, e in zip(starts, ends):
        t0 = t[s]
        t1 = t[min(e, len(t) - 1)]
        ax.axvspan(t0, t1, color=color, alpha=alpha, linewidth=0, label=label if not labeled else None)
        labeled = True


def make_grid(k: int):
    ncols = 4 if k > 6 else (3 if k > 3 else k)
    nrows = math.ceil(k / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.0 * nrows), squeeze=False)
    return fig, axes, nrows, ncols


def plot_quantity(d, idx, names, t, jump_mask, title, ylabel, series, out_path):
    """series = list of (key, label, color, linestyle, linewidth, alpha, optional col_limit)."""
    k = len(idx)
    fig, axes, nrows, ncols = make_grid(k)

    for plot_i, j in enumerate(idx):
        r, c = divmod(plot_i, ncols)
        ax = axes[r][c]
        shade_spans(ax, jump_mask, t, color="tab:orange", alpha=0.18,
                    label="jump phase" if plot_i == 0 else None)

        for key, lbl, color, ls, lw, alpha in series:
            arr = d[key]
            if j >= arr.shape[1]:
                continue
            ax.plot(t, arr[:, j], color=color, lw=lw, ls=ls, alpha=alpha,
                    label=lbl if plot_i == 0 else None)

        ax.set_title(names[j], fontsize=10)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.tick_params(labelsize=8)
        if r == nrows - 1:
            ax.set_xlabel("t (s)", fontsize=9)
        ax.grid(True, alpha=0.3)
        if plot_i == 0:
            ax.legend(fontsize=8, loc="upper right")

    for plot_i in range(k, nrows * ncols):
        r, c = divmod(plot_i, ncols)
        axes[r][c].axis("off")

    fig.suptitle(title, fontsize=13, y=1.00)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=str, help="Path to play_log.npz")
    parser.add_argument("--joints", type=str, nargs="*", default=None, help="Subset of joint names (default: all).")
    parser.add_argument("--jump_threshold", type=float, default=0.05,
                        help="Target base-z rise above walking baseline (m) to count as jump. Default 0.05.")
    args = parser.parse_args()

    d = np.load(args.log, allow_pickle=True)
    names = list(d["joint_names"])
    dt = float(d["dt"][0])
    n = d["applied_torque"].shape[0]
    t = np.arange(n) * dt

    if "motion_anchor_pos_w" in d:
        target_z = d["motion_anchor_pos_w"][:, 2]
        jump_mask = detect_jump_mask(target_z, args.jump_threshold)
        print(f"[INFO] Jump phase: {jump_mask.mean()*100:.1f}% of frames ({jump_mask.sum()}/{n})")
    else:
        print("[WARN] log has no motion_anchor_pos_w; cannot shade jump phase. Re-run play.py.")
        jump_mask = np.zeros(n, dtype=bool)

    if args.joints:
        idx = [names.index(j) for j in args.joints if j in names]
        if not idx:
            raise SystemExit(f"No matching joints. Available: {names}")
    else:
        idx = list(range(len(names)))

    base = args.log.replace(".npz", "")

    plot_quantity(
        d, idx, names, t, jump_mask,
        title="Joint position (rad) — shaded = jump phase",
        ylabel="rad",
        series=[
            ("joint_pos",               "actual",        "tab:blue",  "-",  1.2, 0.9),
            ("joint_pos_target_cmd",    "motion target", "tab:blue",  "--", 1.0, 0.7),
            ("joint_pos_target_drive",  "PD setpoint",   "tab:cyan",  ":",  1.0, 0.8),
        ],
        out_path=f"{base}_pos.png",
    )

    plot_quantity(
        d, idx, names, t, jump_mask,
        title="Joint velocity (rad/s) — shaded = jump phase",
        ylabel="rad/s",
        series=[
            ("joint_vel",            "actual",        "tab:green", "-",  1.2, 0.9),
            ("joint_vel_target_cmd", "motion target", "tab:green", "--", 1.0, 0.7),
        ],
        out_path=f"{base}_vel.png",
    )

    plot_quantity(
        d, idx, names, t, jump_mask,
        title="Joint torque (N·m) — shaded = jump phase",
        ylabel="N·m",
        series=[
            ("applied_torque",  "applied",  "tab:red",    "-",  1.0, 0.9),
            ("computed_torque", "computed", "tab:orange", "--", 0.8, 0.7),
        ],
        out_path=f"{base}_torque.png",
    )

    plt.show()


if __name__ == "__main__":
    main()
