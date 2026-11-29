#!/usr/bin/env python3
"""Regenerate every figure in the Alpha-Kitten paper from the full training logs.

Source of truth is the TensorBoard event files written during training, which
hold every logged point. An earlier version read W&B instead, which returns a
4,000-point random sample per series, so final-window statistics read off the
figures drifted from the logs.

Smoothing is a centred moving average whose window SHRINKS at the edges: near
the start and end of a curve it averages only the points that exist. The
earlier version padded each end with ~40 copies of the single first/last
sample, so one noisy point decided where every curve started and finished
(PPO's Phase-1 entropy appeared to fall from 0.43 to 0.19; the data is flat
at ~0.25).

Usage:
    python paper/make_figures.py [--campaign PATH] [--out paper/figures]
"""
import argparse
import glob
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_CAMPAIGN = REPO / "runs" / "train-run"
TOTAL_GAMES = 1_250_000

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "legend.fontsize": 8,
})

RECIPES = ["A", "A-plus", "B-grpo", "B-ppo", "D"]
COLOR = {
    "A": "#8c564b", "A-plus": "#1f77b4", "B-grpo": "#d62728",
    "B-ppo": "#ff7f0e", "D": "#2ca02c",
}
PHASE1 = ["PPO", "GRPO", "DPO", "SAC", "DREAM"]
PHASE1_COLOR = {
    "PPO": "#1f77b4", "GRPO": "#d62728", "DPO": "#ff7f0e",
    "SAC": "#2ca02c", "DREAM": "#9467bd",
}

# (metric, axis label, log scale) per panel, in 2x2 reading order.
PANELS = {
    "grpo": [
        ("train/policy_loss",       "clipped surrogate",            False),
        ("train/kl",                r"KL($\pi_\theta\|\pi_{ref}$)", True),
        ("train/group_return_mean", "mean return per block",        False),
        ("train/lb_loss",           "MoE load-balance loss",        False),
    ],
    "ppo": [
        ("train/value_loss",  "value loss",         False),
        ("train/approx_kl",   "approx. KL",         True),
        ("train/total_loss",  "total loss",         False),
        ("train/policy_loss", "clipped surrogate",  False),
    ],
}


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def run_dir(campaign, recipe, branch):
    """TensorBoard directory of one Phase-2 run (recipe A is the production run)."""
    base = campaign if recipe == "A" else campaign / "ablations" / recipe
    hits = glob.glob(str(base / f"phase2-{branch}" / "training-*" / "runs" / "*"))
    if len(hits) != 1:
        sys.exit(f"expected one TensorBoard dir for {recipe}/{branch}, found {hits}")
    return hits[0]


def load_scalars(path):
    """Every logged point of every scalar tag in one event directory."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ea = EventAccumulator(path, size_guidance={"scalars": 0})
    ea.Reload()
    out = {}
    for tag in ea.Tags()["scalars"]:
        if tag.startswith("elo/"):
            continue  # per-opponent ratings: hundreds of tags, not plotted
        ev = ea.Scalars(tag)
        x = np.fromiter((e.step for e in ev), dtype=np.int64, count=len(ev))
        y = np.fromiter((e.value for e in ev), dtype=np.float64, count=len(ev))
        order = np.argsort(x, kind="stable")
        out[tag] = (x[order], y[order])
    return out


def load_all(campaign):
    jobs = {f"p1/{a}": str(campaign / "phase1" / "tensorboard" / a.lower()) for a in PHASE1}
    for rec in RECIPES:
        for branch in ("grpo", "ppo"):
            jobs[f"{rec}/{branch}"] = run_dir(campaign, rec, branch)
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        results = dict(zip(jobs, pool.map(load_scalars, jobs.values())))
    return results


def smooth(y, frac=0.02):
    """Centred moving average; the window shrinks at the edges (no padding)."""
    n = max(3, int(len(y) * frac) | 1)
    if len(y) < n:
        return y.copy()
    kernel = np.ones(n)
    total = np.convolve(y, kernel, mode="same")
    count = np.convolve(np.ones_like(y), kernel, mode="same")
    return total / count


def get(data, key, tag):
    if tag not in data[key]:
        sys.exit(f"{key}: no scalar {tag!r}")
    return data[key][tag]


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def save(fig, out_dir, name):
    fig.tight_layout()
    path = out_dir / name
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"wrote {path}")


def phase1_winrate(data, out_dir):
    fig, ax = plt.subplots(figsize=(4.8, 2.9))
    for algo in PHASE1:
        x, y = get(data, f"p1/{algo}", "eval/win_rate_vs_random")
        ax.plot(x / 1e3, 100 * smooth(y, 0.05), lw=1.2, color=PHASE1_COLOR[algo], label=algo)
    ax.axhline(50, color="k", lw=0.8, ls=":")
    ax.text(225, 51, "chance", fontsize=7, color="0.35")
    ax.set_ylim(45, 92)
    ax.set_xlabel("Phase-1 episodes (thousands)")
    ax.set_ylabel("win rate vs. random (%)")
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(ncol=3, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.08))
    save(fig, out_dir, "phase1_all5algos_winrate_vs_random.png")


def phase1_losses(data, out_dir):
    spec = {
        "PPO":   [("train/policy_loss", "policy"), ("train/value_loss", "value")],
        "GRPO":  [("train/policy_loss", "policy"), ("train/kl", "KL")],
        "DPO":   [("train/dpo_loss", "loss on won vs.\nlost game pairs")],
        "SAC":   [("train/actor_loss", "actor"), ("train/q1_loss", "Q1"), ("train/q2_loss", "Q2")],
        "DREAM": [("train/strat_loss", "strategy"), ("train/adv_loss", "advantage")],
    }
    fig, axes = plt.subplots(1, 5, figsize=(10.5, 2.3))
    for ax, algo in zip(axes, PHASE1):
        for (tag, label), color, ls in zip(spec[algo], ("#1f77b4", "#ff7f0e", "#2ca02c"), ("-", "-", "--")):
            x, y = get(data, f"p1/{algo}", tag)
            ax.plot(x / 1e3, smooth(y, 0.005), lw=1.0, color=color, ls=ls, label=label)
        ax.set_title(algo)
        ax.set_xlabel("episodes (k)")
        ax.grid(alpha=0.3, lw=0.5)
        ax.legend(frameon=False, fontsize=7, loc="upper left" if algo == "DPO" else "best")
    axes[0].set_ylabel("training loss")
    save(fig, out_dir, "phase1_all5algos_training_losses.png")


def phase1_entropy_coefficients(data, out_dir):
    fig, (ax_e, ax_c) = plt.subplots(1, 2, figsize=(10, 3.6))
    for algo in ("PPO", "GRPO", "SAC"):
        x, y = get(data, f"p1/{algo}", "train/entropy")
        ax_e.plot(x / 1e3, smooth(y), lw=1.1, color=PHASE1_COLOR[algo], label=algo)
    ax_e.set_ylabel("policy entropy (nats)")
    ax_e.set_xlabel("episodes (thousands)")
    ax_e.legend(frameon=False)
    ax_e.grid(alpha=0.3, lw=0.5)

    tuned = {"PPO": ("train/lr", "learning rate (fixed schedule)"),
             "GRPO": ("train/kl_coeff", r"KL coefficient $\beta$ (rule-based)"),
             "SAC": ("train/alpha", r"temperature $\alpha$ (learned)")}
    for algo, (tag, label) in tuned.items():
        x, y = get(data, f"p1/{algo}", tag)
        # Coefficients are smooth or step-like by construction; plot them raw
        # so the log-scale controller jumps stay visible.
        ax_c.plot(x / 1e3, y, lw=1.0, color=PHASE1_COLOR[algo], label=f"{algo}: {label}")
    ax_c.set_yscale("log")
    ax_c.set_ylabel("value (log scale)")
    ax_c.set_xlabel("episodes (thousands)")
    ax_c.legend(frameon=False)
    ax_c.grid(alpha=0.3, lw=0.5)
    save(fig, out_dir, "phase1_all5algos_entropy_and_coefficients.png")


def phase2_losses(data, branch, out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2))
    for ax, (tag, label, logy) in zip(axes.flat, PANELS[branch]):
        for rec in RECIPES:
            x, y = get(data, f"{rec}/{branch}", tag)
            ax.plot(x / 1e6, smooth(y), lw=1.0, color=COLOR[rec], label=rec)
        ax.set_ylabel(label)
        if logy:
            ax.set_yscale("log")
        ax.grid(alpha=0.3, lw=0.5)
        ax.set_xlim(0, TOTAL_GAMES / 1e6)
    for ax in axes[1]:
        ax.set_xlabel("training games (millions)")
    axes[0][0].legend(ncol=3, frameon=False)
    save(fig, out_dir, f"phase2_{branch}league_5recipes_training_losses.png")


def phase2_entropy(data, out_dir):
    series = {b: {rec: get(data, f"{rec}/{b}", "train/entropy") for rec in RECIPES}
              for b in ("grpo", "ppo")}
    sm = {b: {rec: smooth(y) for rec, (_, y) in s.items()} for b, s in series.items()}
    lo = min(v.min() for s in sm.values() for v in s.values())
    hi = max(v.max() for s in sm.values() for v in s.values())
    pad = 0.03 * (hi - lo)
    for branch in ("grpo", "ppo"):
        fig, ax = plt.subplots(figsize=(4.85, 2.9))
        for rec in RECIPES:
            x, _ = series[branch][rec]
            ax.plot(x / 1e6, sm[branch][rec], lw=1.1, color=COLOR[rec], label=rec)
        ax.set_ylim(lo - pad, hi + pad)  # shared y axis across the two panels
        ax.set_xlim(0, TOTAL_GAMES / 1e6)
        ax.set_xlabel("training games (millions)")
        ax.set_ylabel("policy entropy (nats)")
        ax.grid(alpha=0.3, lw=0.5)
        ax.legend(ncol=3, frameon=False)
        save(fig, out_dir, f"phase2_{branch}league_5recipes_policy_entropy.png")


def phase2_fixed_fraction(data, out_dir):
    # Recipe A predates the metric, so it has no curve here.
    fig, ax = plt.subplots(figsize=(5.0, 2.9))
    for rec in RECIPES[1:]:
        for branch, ls, alpha in (("grpo", "-", 1.0), ("ppo", "--", 0.6)):
            x, y = get(data, f"{rec}/{branch}", "league/fixed_opponent_fraction")
            ax.plot(x / 1e6, y, lw=1.2, ls=ls, alpha=alpha, color=COLOR[rec],
                    label=rec if branch == "grpo" else None)
    ax.plot([], [], color="0.4", ls="--", lw=1.2, label="(dashed: PPO league)")
    ax.axhline(0.5, color="k", lw=0.8, ls=":")
    ax.text(0.015, 0.52, "half the games", fontsize=7, color="0.35")
    ax.set_xlim(0, TOTAL_GAMES / 1e6)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("training games (millions)")
    ax.set_ylabel("fraction vs.\nfixed opponents")
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(ncol=2, frameon=False)
    save(fig, out_dir, "phase2_allruns_fixed_opponent_fraction.png")


def phase2_distillation(data, out_dir):
    teachers = [("ppo", "PPO"), ("grpo", "GRPO"), ("dpo", "DPO"),
                ("sac", "SAC"), ("dream", "DREAM"), ("rule_based_teacher", "rule-based")]
    fig, ax = plt.subplots(figsize=(4.95, 2.9))
    for tag, label in teachers:
        x, y = get(data, "A-plus/grpo", f"distill_v2/kl_{tag}")
        ax.plot(x, y, lw=1.0, label=label)  # logged every 10 distillation steps
    ax.set_yscale("log")
    ax.axvline(2500, color="k", lw=0.8, ls=":")  # part 2 (DAgger, student games) starts
    ax.text(2540, ax.get_ylim()[0] * 1.5, "part 2", fontsize=7, color="0.35")
    ax.set_xlabel("distillation step")
    ax.set_ylabel(r"KL(teacher $\|$ expert)")
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(ncol=3, frameon=False)
    save(fig, out_dir, "phase2_Aplus_distillation_kl_per_teacher.png")


def phase2_online_elo(data, out_dir):
    for branch in ("grpo", "ppo"):
        fig, ax = plt.subplots(figsize=(4.95, 2.8))
        for rec in RECIPES:
            x, y = get(data, f"{rec}/{branch}", "league/elo_super")
            ax.plot(x / 1e6, smooth(y, 0.005), lw=1.0, color=COLOR[rec], label=rec)
        ax.set_xlim(0, TOTAL_GAMES / 1e6)
        ax.set_xlabel("training games (millions)")
        ax.set_ylabel("online league Elo")
        ax.grid(alpha=0.3, lw=0.5)
        ax.legend(ncol=3, frameon=False)
        save(fig, out_dir, f"phase2_{branch}league_5recipes_online_elo.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default=str(DEFAULT_CAMPAIGN),
                    help="campaign root holding phase1/, phase2-*/ and ablations/")
    ap.add_argument("--out", default=str(REPO / "paper" / "figures"))
    args = ap.parse_args()
    campaign = pathlib.Path(args.campaign)
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_all(campaign)
    phase1_winrate(data, out_dir)
    phase1_losses(data, out_dir)
    phase1_entropy_coefficients(data, out_dir)
    for branch in ("grpo", "ppo"):
        phase2_losses(data, branch, out_dir)
    phase2_entropy(data, out_dir)
    phase2_fixed_fraction(data, out_dir)
    phase2_distillation(data, out_dir)
    phase2_online_elo(data, out_dir)


if __name__ == "__main__":
    main()
