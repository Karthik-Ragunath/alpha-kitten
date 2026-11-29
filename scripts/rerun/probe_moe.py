#!/usr/bin/env python3
"""Does the mixture-of-experts head actually do anything?

The load-balance loss says the gate spreads traffic over ~5.8 of 6 experts,
but a balanced gate is not the same as a useful one: if every expert proposes
the same action, routing is decorative and the MoE is a very expensive linear
head. This probe runs real games and asks four questions per state.

  1. ROUTING      which experts does the gate select, and how evenly?
  2. DISAGREEMENT do the two selected experts even want different actions?
  3. DECISIVENESS does the mixture pick a different action than the top-1
                  expert alone would?  <- the isolating test
  4. STRUCTURE    is routing conditioned on the game phase, or is it noise?

Usage:
  python scripts/rerun/probe_moe.py --ckpt <path> --label A --games 200
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from scripts.elo_tournament import create_agent, play_pair_batched  # noqa: E402

PHASE_SLICE = slice(153, 160)  # one-hot game phase in the 512-d observation


class Probe:
    """Records gate behaviour on every batched forward the agent performs."""

    def __init__(self, agent):
        self.agent = agent
        self.rows = []
        self._orig = agent.select_actions_batch
        agent.select_actions_batch = self._wrapped

    def _wrapped(self, obs, mask):
        self._record(obs, mask)
        return self._orig(obs, mask)

    @torch.no_grad()
    def _record(self, obs, mask):
        a = self.agent
        dev = next(a.backbone.parameters()).device
        o = torch.as_tensor(obs, dtype=torch.float32, device=dev)
        m = torch.as_tensor(mask, dtype=torch.bool, device=dev)

        feats = a.backbone(o)
        moe = a.moe_policy
        gate_w, _ = moe.gating(feats)                      # (B, E) sparse top-2
        per_expert = torch.stack([e(feats) for e in moe.experts], 1)  # (B, E, A)

        neg = torch.finfo(per_expert.dtype).min
        masked = per_expert.masked_fill(~m.unsqueeze(1), neg)
        expert_act = masked.argmax(-1)                     # (B, E) each expert's pick

        mix = (gate_w.unsqueeze(-1) * per_expert).sum(1).masked_fill(~m, neg)
        mix_act = mix.argmax(-1)                           # (B,) the real decision

        order = gate_w.argsort(-1, descending=True)
        e1, e2 = order[:, 0], order[:, 1]
        b = torch.arange(len(o), device=dev)

        # what the top-1 expert would do on its own, ignoring the mixture
        solo_act = expert_act[b, e1]

        w1 = gate_w[b, e1]
        phase = o[:, PHASE_SLICE].argmax(-1)

        for i in range(len(o)):
            self.rows.append({
                "e1": int(e1[i]), "e2": int(e2[i]), "w1": float(w1[i]),
                "disagree": int(expert_act[b, e1][i] != expert_act[b, e2][i]),
                "flipped": int(mix_act[i] != solo_act[i]),
                "phase": int(phase[i]),
                "n_legal": int(m[i].sum()),
            })


def summarise(rows, num_experts):
    n = len(rows)
    top1 = np.bincount([r["e1"] for r in rows], minlength=num_experts) / n
    used = np.zeros(num_experts)
    for r in rows:
        used[r["e1"]] += r["w1"]
        used[r["e2"]] += 1.0 - r["w1"]
    used /= n
    lb = num_experts * float((used ** 2).sum())

    # routing structure: how far each phase's top-1 distribution sits from the
    # marginal, in total variation. 0 = gate ignores phase entirely.
    by_phase = defaultdict(list)
    for r in rows:
        by_phase[r["phase"]].append(r["e1"])
    tv = {}
    for ph, es in sorted(by_phase.items()):
        if len(es) < 50:
            continue
        p = np.bincount(es, minlength=num_experts) / len(es)
        tv[ph] = {"n": len(es), "tv": float(0.5 * np.abs(p - top1).sum())}

    return {
        "states": n,
        "top1_share": [round(float(x), 4) for x in top1],
        "gate_mass": [round(float(x), 4) for x in used],
        "lb_loss": round(lb, 4),
        "effective_experts": round(num_experts / lb, 3),
        "mean_top1_weight": round(float(np.mean([r["w1"] for r in rows])), 4),
        "disagree_rate": round(float(np.mean([r["disagree"] for r in rows])), 4),
        "flip_rate": round(float(np.mean([r["flipped"] for r in rows])), 4),
        "mean_legal_actions": round(float(np.mean([r["n_legal"] for r in rows])), 2),
        "phase_tv": tv,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--opponent", default="random")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-games", type=int, default=50)
    ap.add_argument("--max-turns", type=int, default=1000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from src.environment.exploding_kittens_env import set_default_base_game_only
    set_default_base_game_only(True)   # same game as every tournament

    agent = create_agent("super_agent", args.ckpt, args.label, device=args.device)
    opp = create_agent(args.opponent, None, args.opponent, device=args.device)

    probe = Probe(agent)
    play_pair_batched(agent, opp, args.games, args.seed,
                      args.max_turns, args.batch_games,
                      label_a=args.label, label_b=args.opponent)

    out = summarise(probe.rows, agent.moe_policy.num_experts)
    out["label"] = args.label
    out["ckpt"] = args.ckpt
    out["games"] = args.games
    print(json.dumps(out, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
