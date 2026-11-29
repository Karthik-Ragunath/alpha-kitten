"""Offline Elo tournament: dense round-robin between arbitrary checkpoints.

The tournament engine behind a trustworthy Elo table (e.g. for the paper).
It takes arbitrary entrants (LABEL:AGENT_TYPE[:CHECKPOINT], so multiple
super-agent checkpoints can compete), plays a dense seat-alternating round-robin, and fits Elo by maximum
likelihood (Bradley-Terry, draws = 0.5) instead of online K=32 updates.
That makes the ratings order-independent and gives every game equal weight
— the two flaws that made the Phase-2 league table scramble the ranking
within the training plateau (the league rated each snapshot from only the
handful of PFSP games it happened to play, in arrival order; verified
failure case: it ranked snapshot 195024 at 1364 far above 235024 at 1240,
yet g235000 beats g195000 head-to-head 108-75 over 300 games). It also computes bootstrap 95%
confidence intervals, so the paper table can show which gaps are
meaningful. Per-pair results stream to results.jsonl as they finish, and
--resume skips completed pairs if the run gets interrupted.

The paper's qualifiers, super Elo and playoff are run through
scripts/rerun/run_ablation.sh and scripts/rerun/run_playoff.sh; README.md
lists the arguments used.

Method:
  - Every pair of entrants plays --games seat-alternating games.
  - Ratings are fit by maximum likelihood on the full result matrix
    (Bradley-Terry in Elo units: E = 1/(1+10^(-diff/400)), draws = 0.5),
    so the fit is order-independent and uses every game equally.
  - 95%% confidence intervals via bootstrap over game outcomes.
  - Ratings are centered so the mean is 1200 (only differences matter).
  - Per-pair results are appended to results.jsonl as they finish;
    rerun with --resume to skip already-played pairs after an interruption.

Output (written to --out):
  elo_table.md / elo_table.csv  ranked table with Elo, 95% CI, W/D/L, score%
  win_matrix.md                 per-pair win% and draw% (the draw column
                                documents the stalling behavior for the paper)
  results.jsonl                 raw per-pair results (streamed, resumable)
  config.json                   entrants + settings for reproducibility

Usage:
    PYTHONPATH=. python scripts/elo_tournament.py \
        --entrant super_g195000:super_agent:/path/to/super_agent_g195000.pt \
        --entrant grpo:grpo:checkpoints/grpo_ep100000.pt \
        --entrant rule_based:rule_based \
        --entrant random:random \
        --games 300 --out /path/to/output-dir

Entrant format:  LABEL:AGENT_TYPE[:CHECKPOINT]
  LABEL       unique name shown in the table (e.g. super_g195000)
  AGENT_TYPE  one of: random, rule_based, ppo, grpo, dpo, sac, dream, super_agent
  CHECKPOINT  optional path to a .pt file (required for a meaningful NN agent)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from src.agents.base_agent import BaseAgent
from src.agents.random_agent import RandomAgent
from src.agents.rule_based_agent import RuleBasedAgent
from src.agents.ppo_agent import PPOAgent
from src.agents.grpo_agent import GRPOAgent
from src.agents.dpo_agent import DPOAgent
from src.agents.sac_agent import SACAgent
from src.agents.dream_agent import DREAMAgent
from src.phase2.super_agent import SuperAgent
from src.environment.action_space import NUM_ACTIONS
from src.environment.observation import OBS_DIM
from src.environment.exploding_kittens_env import ExplodingKittensEnv


AGENT_REGISTRY = {
    "random": RandomAgent,
    "rule_based": RuleBasedAgent,
    "ppo": PPOAgent,
    "grpo": GRPOAgent,
    "dpo": DPOAgent,
    "sac": SACAgent,
    "dream": DREAMAgent,
    "super_agent": SuperAgent,
}


def infer_super_agent_shape(checkpoint: str) -> tuple[int, int]:
    """Read (num_experts, d_model) from a SuperAgent checkpoint."""
    import torch

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    num_experts = sum(
        1 for k in ckpt["moe_policy"] if k.startswith("experts.") and k.endswith(".weight")
    )
    d_model = ckpt["backbone"]["segment_proj.weight"].shape[0]
    return num_experts, d_model


def create_agent(agent_type: str, checkpoint: str | None, label: str,
                 device: str = "cpu") -> BaseAgent:
    if agent_type not in AGENT_REGISTRY:
        print(f"Unknown agent type '{agent_type}' for entrant '{label}'. "
              f"Available: {list(AGENT_REGISTRY.keys())}")
        sys.exit(1)

    cls = AGENT_REGISTRY[agent_type]
    if agent_type in ("random", "rule_based"):
        agent = cls(NUM_ACTIONS, OBS_DIM, seed=42)
    elif agent_type == "super_agent":
        num_experts, d_model = 5, 256
        if checkpoint:
            num_experts, d_model = infer_super_agent_shape(checkpoint)
        agent = cls(NUM_ACTIONS, OBS_DIM, agent_id=label,
                    num_experts=num_experts, d_model=d_model,
                    device=device)
    else:
        agent = cls(NUM_ACTIONS, OBS_DIM, agent_id=label)

    if checkpoint:
        path = Path(checkpoint)
        if not path.exists():
            print(f"Checkpoint not found for entrant '{label}': {checkpoint}")
            sys.exit(1)
        agent.load(path)
        print(f"  {label}: loaded {agent_type} from {checkpoint}")
    else:
        print(f"  {label}: {agent_type} (no checkpoint)")
    return agent


def play_pair(
    agent_a: BaseAgent,
    agent_b: BaseAgent,
    num_games: int,
    seed: int,
    max_turns: int,
    move_logger=None,
    label_a: str = "a",
    label_b: str = "b",
) -> dict:
    """Seat-alternating head-to-head. Mirrors scripts/inference.py exactly
    (select_action without average-strategy mode) so results are comparable
    with the Phase-A/C eval batteries."""
    # Agents sample actions from the PROCESS-WIDE torch RNG (SuperAgent uses
    # torch.distributions.Categorical.sample()). Without reseeding here a
    # pair's games depend on every sample drawn by every earlier pair, which
    # makes the tournament order-dependent: --resume and --shard would both
    # change results. Seeding from the pair's own seed makes each pair
    # reproducible on its own.
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))
    env = ExplodingKittensEnv(num_players=2, max_turns=max_turns)
    wins_a = wins_b = draws = 0
    steps_all = []

    for i in range(num_games):
        if i % 2 == 0:
            agents = {"player_0": agent_a, "player_1": agent_b}
            a_is_p0 = True
        else:
            agents = {"player_0": agent_b, "player_1": agent_a}
            a_is_p0 = False

        env.reset(seed=seed + i)
        steps = 0
        moves = [] if move_logger is not None else None
        while steps < 5000:
            name = env.agent_selection
            if env.terminations.get(name, False) or env.truncations.get(name, False):
                if all(env.terminations.get(a, False) or env.truncations.get(a, False)
                       for a in env.agents):
                    break
                env.step(0)
                steps += 1
                continue
            obs_dict = env.observe(name)
            if obs_dict is None:
                break
            action = agents[name].select_action(
                obs_dict["observation"], obs_dict["action_mask"])
            if moves is not None:
                moves.append({"player_idx": env.agent_name_mapping[name],
                              "action": int(action)})
            env.step(action)
            steps += 1
        steps_all.append(steps)

        winner = env.state.winner if env.state else None
        if move_logger is not None:
            p0_label = label_a if a_is_p0 else label_b
            p1_label = label_b if a_is_p0 else label_a
            move_logger.log_game(
                i, {0: p0_label, 1: p1_label}, moves, winner,
                seed=seed + i, total_steps=steps,
            )
        if winner is None:
            draws += 1
        else:
            winner_is_p0 = (winner == 0)
            if winner_is_p0 == a_is_p0:
                wins_a += 1
            else:
                wins_b += 1

    return {
        "a_wins": wins_a,
        "b_wins": wins_b,
        "draws": draws,
        "games": num_games,
        "avg_steps": float(np.mean(steps_all)),
        "seed": seed,
    }


def play_pair_batched(
    agent_a: BaseAgent,
    agent_b: BaseAgent,
    num_games: int,
    seed: int,
    max_turns: int,
    batch_size: int,
    move_logger=None,
    label_a: str = "a",
    label_b: str = "b",
) -> dict:
    """Same head-to-head as play_pair, but advancing `batch_size` games in
    lockstep so each agent answers one batched forward pass per step instead
    of one batch-1 forward per move.

    The games are completely independent: each has its own env, its own deck
    seed (seed + i, identical to the sequential path), its own move list and
    its own result slot. Batching only changes how their observations are
    carried to the network - never which game is which.

    NOT bit-identical to play_pair. A batched Categorical draw interleaves the
    games' samples, where sequential play drains one game before starting the
    next, so the two consume the RNG in different orders and play different
    (equally valid) games. This is the same class of difference as CPU vs GPU.
    What IS guaranteed, and is what sharding and --resume depend on:
      * a pair reproduces itself exactly, given the same batch_size
      * a pair's result never depends on which other pairs ran before it
    batch_size is therefore part of the measurement and must be held fixed
    across a tournament.
    """
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))

    wins_a = wins_b = draws = 0
    steps_all: list[int] = []

    for start in range(0, num_games, batch_size):
        chunk = list(range(start, min(start + batch_size, num_games)))

        envs, seats, moves, steps, done = {}, {}, {}, {}, set()
        for i in chunk:
            e = ExplodingKittensEnv(num_players=2, max_turns=max_turns)
            e.reset(seed=seed + i)
            envs[i] = e
            # even games: A sits in player_0. Identical to the sequential path.
            seats[i] = (i % 2 == 0)
            moves[i] = [] if move_logger is not None else None
            steps[i] = 0

        while len(done) < len(chunk):
            # Drive every game to the point where it needs a policy decision,
            # resolving terminal bookkeeping (which consumes no randomness).
            pending: dict[str, list] = {}
            for i in chunk:
                if i in done:
                    continue
                e = envs[i]
                while True:
                    if steps[i] >= 5000:
                        done.add(i); break
                    name = e.agent_selection
                    if e.terminations.get(name, False) or e.truncations.get(name, False):
                        if all(e.terminations.get(a, False) or e.truncations.get(a, False)
                               for a in e.agents):
                            done.add(i); break
                        e.step(0); steps[i] += 1
                        continue
                    obs_dict = e.observe(name)
                    if obs_dict is None:
                        done.add(i); break
                    a_is_p0 = seats[i]
                    is_p0 = (name == "player_0")
                    who = "a" if (is_p0 == a_is_p0) else "b"
                    pending.setdefault(who, []).append((i, name, obs_dict))
                    break

            if not pending:
                break

            # One forward pass per agent over all of its waiting games.
            for who, items in pending.items():
                agent = agent_a if who == "a" else agent_b
                obs = np.stack([d["observation"] for _, _, d in items])
                msk = np.stack([d["action_mask"] for _, _, d in items])
                if hasattr(agent, "select_actions_batch") and len(items) > 1:
                    actions = agent.select_actions_batch(obs, msk)
                else:
                    actions = [agent.select_action(d["observation"], d["action_mask"])
                               for _, _, d in items]
                for (i, name, _), action in zip(items, actions):
                    e = envs[i]
                    if moves[i] is not None:
                        moves[i].append({"player_idx": e.agent_name_mapping[name],
                                         "action": int(action)})
                    e.step(int(action))
                    steps[i] += 1

        for i in chunk:
            e = envs[i]
            winner = e.state.winner if e.state else None
            steps_all.append(steps[i])
            if move_logger is not None:
                a_is_p0 = seats[i]
                move_logger.log_game(
                    i,
                    {0: label_a if a_is_p0 else label_b,
                     1: label_b if a_is_p0 else label_a},
                    moves[i], winner, seed=seed + i, total_steps=steps[i],
                )
            if winner is None:
                draws += 1
            elif (winner == 0) == seats[i]:
                wins_a += 1
            else:
                wins_b += 1

    return {
        "a_wins": wins_a,
        "b_wins": wins_b,
        "draws": draws,
        "games": num_games,
        "avg_steps": float(np.mean(steps_all)),
        "seed": seed,
    }


def fit_elo_mle(
    labels: list[str],
    pair_results: dict[tuple[str, str], dict],
    n_bootstrap: int = 500,
    rng_seed: int = 0,
) -> dict[str, dict]:
    """Maximum-likelihood Elo (Bradley-Terry) fit with bootstrap 95% CIs.

    Draws count as half a win for each side. Half a drawn game is added to
    every pair as regularization so an entrant with a perfect score cannot
    diverge to +infinity (effect on 300-game pairs is negligible).
    """
    idx = {l: i for i, l in enumerate(labels)}
    n_agents = len(labels)
    # SORTED, not insertion order. pair_results is a dict, so its order depends
    # on the order pairs were played/merged - which differs between a serial
    # run and a sharded one. The ratings are order-free (the log-likelihood is
    # a sum), but the bootstrap assigns its seeded draws per pair position, so
    # an unsorted list makes the CIs depend on execution order.
    pairs = sorted(pair_results.keys())
    n_pairs = len(pairs)

    ia = np.array([idx[a] for a, _ in pairs])
    ib = np.array([idx[b] for _, b in pairs])
    n = np.array([pair_results[p]["games"] for p in pairs], dtype=float)
    w = np.array([pair_results[p]["a_wins"] for p in pairs], dtype=float)
    d = np.array([pair_results[p]["draws"] for p in pairs], dtype=float)

    # Incidence matrix: rating diff for pair p is (M.T @ r)[p]
    M = np.zeros((n_agents, n_pairs))
    M[ia, np.arange(n_pairs)] = 1.0
    M[ib, np.arange(n_pairs)] = -1.0

    games_per_agent = np.abs(M) @ (n + 0.5)

    def fit(scores: np.ndarray, n_reg: np.ndarray) -> np.ndarray:
        """Gradient ascent on the Bradley-Terry log-likelihood.

        scores: (B, P) score of entrant a per pair; n_reg: (P,) games per pair.
        Returns (B, N) ratings centered on 1200.
        """
        B = scores.shape[0]
        r = np.zeros((B, n_agents))
        lr = 40.0
        for _ in range(4000):
            diff = (r @ M) / 400.0                      # (B, P)
            expected = 1.0 / (1.0 + 10.0 ** (-diff))    # (B, P)
            resid = scores - n_reg * expected           # (B, P)
            grad = resid @ M.T                          # (B, N)
            r += lr * grad / games_per_agent
            r -= r.mean(axis=1, keepdims=True)
            if np.max(np.abs(grad) / games_per_agent) < 1e-7:
                break
        return 1200.0 + r

    # Regularization: half a drawn game per pair
    n_reg = n + 0.5
    s_obs = (w + 0.5 * d + 0.25)[None, :]
    ratings = fit(s_obs, n_reg)[0]

    # Bootstrap: resample each pair's outcomes from its empirical W/D/L
    rng = np.random.default_rng(rng_seed)
    probs = np.stack([w / n, d / n, 1.0 - (w + d) / n], axis=1).clip(0, 1)
    boot_scores = np.empty((n_bootstrap, n_pairs))
    for p in range(n_pairs):
        counts = rng.multinomial(int(n[p]), probs[p] / probs[p].sum(), size=n_bootstrap)
        boot_scores[:, p] = counts[:, 0] + 0.5 * counts[:, 1] + 0.25
    boot_ratings = fit(boot_scores, n_reg)

    lo = np.percentile(boot_ratings, 2.5, axis=0)
    hi = np.percentile(boot_ratings, 97.5, axis=0)

    out = {}
    for label, i in idx.items():
        total_w = w[ia == i].sum() + (n - w - d)[ib == i].sum()
        total_d = d[ia == i].sum() + d[ib == i].sum()
        total_n = n[ia == i].sum() + n[ib == i].sum()
        out[label] = {
            "elo": float(ratings[i]),
            "ci_low": float(lo[i]),
            "ci_high": float(hi[i]),
            "wins": int(total_w),
            "draws": int(total_d),
            "losses": int(total_n - total_w - total_d),
            "games": int(total_n),
            "score_pct": float((total_w + 0.5 * total_d) / total_n * 100),
        }
    return out


def render_tables(labels, pair_results, elo_table, args, elapsed) -> tuple[str, str]:
    """Return (ranking markdown, win-matrix markdown)."""
    ranked = sorted(elo_table.items(), key=lambda kv: -kv[1]["elo"])

    lines = [
        f"# Offline Elo tournament ({args.games} games per pair)",
        "",
        f"Method: round-robin, seat-alternating; maximum-likelihood Elo "
        f"(Bradley-Terry, draws = 0.5) with {args.bootstrap}-sample bootstrap "
        f"95% CIs; ratings centered on mean 1200. "
        f"Total: {len(pair_results) * args.games} games in {elapsed/60:.1f} min.",
        "",
        "| Rank | Entrant | Elo | 95% CI | W / D / L | Score% |",
        "|---|---|---|---|---|---|",
    ]
    for rank, (label, s) in enumerate(ranked, 1):
        lines.append(
            f"| {rank} | {label} | **{s['elo']:.0f}** | "
            f"[{s['ci_low']:.0f}, {s['ci_high']:.0f}] | "
            f"{s['wins']} / {s['draws']} / {s['losses']} | {s['score_pct']:.1f}% |"
        )
    ranking_md = "\n".join(lines) + "\n"

    order = [l for l, _ in ranked]
    lines = [
        "# Win-rate matrix (row's win% vs column; draws excluded from numerator)",
        "",
        "| | " + " | ".join(order) + " |",
        "|---|" + "---|" * len(order),
    ]
    for a in order:
        row = [a]
        for b in order:
            if a == b:
                row.append("—")
                continue
            res = pair_results.get((a, b))
            if res is not None:
                wr, dr = res["a_wins"] / res["games"], res["draws"] / res["games"]
            else:
                res = pair_results[(b, a)]
                wr, dr = res["b_wins"] / res["games"], res["draws"] / res["games"]
            row.append(f"{wr:.0%} ({dr:.0%} dr)")
        lines.append("| " + " | ".join(row) + " |")
    matrix_md = "\n".join(lines) + "\n"
    return ranking_md, matrix_md


def main():
    parser = argparse.ArgumentParser(
        description="Offline round-robin Elo tournament between checkpoints",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--entrant", action="append", required=True,
                        help="LABEL:AGENT_TYPE[:CHECKPOINT] (repeatable)")
    parser.add_argument("--games", type=int, default=300, help="Games per pair")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-turns", type=int, default=300)
    parser.add_argument("--bootstrap", type=int, default=500,
                        help="Bootstrap samples for the 95%% CIs")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--resume", action="store_true",
                        help="Skip pairs already present in <out>/results.jsonl")
    parser.add_argument("--base-game-only", action="store_true",
                        help="Official 2022 base-game ruleset")
    parser.add_argument("--batch-games", type=int, default=1, metavar="B",
                        help="Advance B games of a pair in lockstep so each "
                             "agent does ONE batched forward per step instead "
                             "of B batch-1 forwards. 1 = the original "
                             "sequential path. B>1 is NOT bit-identical to "
                             "B=1 (the games interleave their RNG draws), but "
                             "is self-reproducible and order-independent, so "
                             "--shard and --resume stay correct. Hold B fixed "
                             "across a tournament.")
    parser.add_argument("--shard", default=None, metavar="I/N",
                        help="Play only pairs where (index-1) %% N == I "
                             "(I is 0-based). Per-pair seeds depend on the "
                             "pair's index in the FULL list, so a sharded "
                             "run reproduces the serial one exactly. Each "
                             "shard needs its own --out; merge the "
                             "results.jsonl files and re-run with --resume "
                             "over the full entrant list to fit Elo.")
    parser.add_argument("--device", default="cpu",
                        help="Torch device for super_agent entrants "
                             "(e.g. cuda). Default cpu preserves prior "
                             "behaviour; the MoE backbone is ~100x slower "
                             "there for batch-1 tournament play.")
    parser.add_argument("--log-moves", action="store_true",
                        help="Write every move of every game to "
                             "<out>/game-moves/<pairA>_vs_<pairB>.log")
    args = parser.parse_args()

    from src.environment.exploding_kittens_env import set_default_base_game_only
    set_default_base_game_only(args.base_game_only)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"

    entrants = []  # (label, agent_type, ckpt)
    for spec in args.entrant:
        parts = spec.split(":", 2)
        label, agent_type = parts[0], parts[1]
        ckpt = parts[2] if len(parts) == 3 else None
        entrants.append((label, agent_type, ckpt))
    labels = [e[0] for e in entrants]
    if len(set(labels)) != len(labels):
        print("Entrant labels must be unique.")
        sys.exit(1)

    (out_dir / "config.json").write_text(json.dumps({
        "entrants": [{"label": l, "agent": a, "ckpt": c} for l, a, c in entrants],
        "games": args.games, "seed": args.seed, "max_turns": args.max_turns,
        "batch_games": args.batch_games, "device": args.device,
        "shard": args.shard,
    }, indent=2))

    print("\nLoading entrants...")
    agents = {label: create_agent(atype, ckpt, label, args.device)
              for label, atype, ckpt in entrants}

    pair_results: dict[tuple[str, str], dict] = {}
    if args.resume and results_path.exists():
        for line in results_path.read_text().splitlines():
            rec = json.loads(line)
            pair_results[(rec["a"], rec["b"])] = rec
        print(f"\nResume: {len(pair_results)} pairs loaded from {results_path}")
    elif results_path.exists():
        results_path.unlink()

    pairs = list(combinations(labels, 2))
    shard_i = shard_n = None
    if args.shard:
        shard_i, shard_n = (int(x) for x in args.shard.split("/"))
        if not (0 <= shard_i < shard_n):
            print(f"--shard {args.shard}: need 0 <= I < N"); sys.exit(1)
    mine = sum(1 for k in range(1, len(pairs) + 1)
               if shard_n is None or (k - 1) % shard_n == shard_i)
    print(f"\n{len(labels)} entrants, {len(pairs)} pairs, {args.games} games each"
          + (f"  [shard {shard_i}/{shard_n}: {mine} pairs]" if shard_n else
             f" = {len(pairs) * args.games} games total") + "\n")

    start = time.time()
    for k, (la, lb) in enumerate(pairs, 1):
        if shard_n is not None and (k - 1) % shard_n != shard_i:
            continue
        if (la, lb) in pair_results:
            print(f"  [{k:>2}/{len(pairs)}] {la} vs {lb}: skipped (resumed)")
            continue
        t0 = time.time()
        pair_move_logger = None
        if args.log_moves:
            from src.utils.move_logger import MoveLogger
            pair_move_logger = MoveLogger(
                Path(args.out) / "game-moves" / f"{la}_vs_{lb}.log",
                single_file=True,
            )
        if args.batch_games > 1:
            res = play_pair_batched(
                agents[la], agents[lb], args.games,
                seed=args.seed + k * 100000, max_turns=args.max_turns,
                batch_size=args.batch_games,
                move_logger=pair_move_logger, label_a=la, label_b=lb)
        else:
            res = play_pair(agents[la], agents[lb], args.games,
                            seed=args.seed + k * 100000, max_turns=args.max_turns,
                            move_logger=pair_move_logger, label_a=la, label_b=lb)
        if pair_move_logger is not None:
            pair_move_logger.close()
        res.update({"a": la, "b": lb})
        pair_results[(la, lb)] = res
        with open(results_path, "a") as f:
            f.write(json.dumps(res) + "\n")
        print(f"  [{k:>2}/{len(pairs)}] {la} vs {lb}: "
              f"{res['a_wins']}W-{res['b_wins']}L-{res['draws']}D "
              f"(avg {res['avg_steps']:.0f} steps, {time.time()-t0:.0f}s, "
              f"total {(time.time()-start)/60:.1f}min)", flush=True)
    elapsed = time.time() - start

    if shard_n is not None:
        print(f"\nShard {shard_i}/{shard_n} complete: "
              f"{mine} pairs in {elapsed/60:.1f} min -> {results_path}\n"
              f"Merge every shard's results.jsonl into the parent --out and "
              f"re-run with --resume (no --shard) to fit Elo.")
        return

    print("\nFitting maximum-likelihood Elo + bootstrap CIs...")
    elo_table = fit_elo_mle(labels, pair_results, n_bootstrap=args.bootstrap,
                            rng_seed=args.seed)

    ranking_md, matrix_md = render_tables(labels, pair_results, elo_table, args, elapsed)
    (out_dir / "elo_table.md").write_text(ranking_md)
    (out_dir / "win_matrix.md").write_text(matrix_md)
    with open(out_dir / "elo_table.csv", "w") as f:
        f.write("rank,entrant,elo,ci_low,ci_high,wins,draws,losses,games,score_pct\n")
        for rank, (label, s) in enumerate(
                sorted(elo_table.items(), key=lambda kv: -kv[1]["elo"]), 1):
            f.write(f"{rank},{label},{s['elo']:.1f},{s['ci_low']:.1f},"
                    f"{s['ci_high']:.1f},{s['wins']},{s['draws']},{s['losses']},"
                    f"{s['games']},{s['score_pct']:.2f}\n")

    print()
    print(ranking_md)
    print(matrix_md)
    print(f"Wrote elo_table.md, elo_table.csv, win_matrix.md, results.jsonl to {out_dir}")


if __name__ == "__main__":
    main()
