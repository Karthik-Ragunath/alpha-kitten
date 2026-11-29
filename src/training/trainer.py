"""Generic training loop."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import yaml

from src.agents.base_agent import BaseAgent
from src.agents.random_agent import RandomAgent
from src.training.self_play import SelfPlayManager
from src.utils.logger import TrainingLogger
from src.utils.metrics import evaluate_agents


class Trainer:
    """Generic trainer that runs self-play + evaluation loop."""

    def __init__(
        self,
        agent: BaseAgent,
        config: dict,
        log_dir: str = "runs/",
        experiment_name: str = "default",
    ):
        self.agent = agent
        self.config = config
        training_cfg = config.get("training", {})
        self.num_players = config.get("environment", {}).get("num_players", 2)
        self.total_episodes = training_cfg.get("total_episodes", 10000)
        self.eval_interval = training_cfg.get("eval_interval", 1000)
        self.eval_games = training_cfg.get("eval_games", 100)
        self.checkpoint_interval = training_cfg.get("checkpoint_interval", 5000)
        self.checkpoint_dir = Path(training_cfg.get("checkpoint_dir", "checkpoints/"))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        tb_log_dir = training_cfg.get("log_dir", log_dir)
        self.logger = TrainingLogger(
            tb_log_dir,
            experiment_name,
            wandb_project=training_cfg.get("wandb_project"),
            wandb_run_name=training_cfg.get("wandb_run_name"),
            wandb_dir=training_cfg.get("wandb_dir"),
            wandb_config=config,
            wandb_tags=[experiment_name, "phase1"],
        )
        self.self_play = SelfPlayManager(num_players=self.num_players)
        self.baseline = RandomAgent(agent.num_actions, agent.obs_dim, seed=0)

        self._file_logger = self._setup_file_logger(
            training_cfg.get("log_file_dir"), experiment_name,
        )

        # Optional move-level game logging (training.log_moves: true).
        self._move_logger = None
        if training_cfg.get("log_moves") and training_cfg.get("log_file_dir"):
            from src.utils.move_logger import MoveLogger
            self._move_logger = MoveLogger(
                Path(training_cfg["log_file_dir"]) / "game-moves" / experiment_name,
                prefix=f"phase_1-{experiment_name}",
            )

    @staticmethod
    def _setup_file_logger(log_file_dir: str | None, name: str) -> logging.Logger:
        logger = logging.getLogger(f"trainer.{name}")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        if log_file_dir:
            log_path = Path(log_file_dir)
            log_path.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(log_path / f"{name}_training.log")
            fh.setFormatter(logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
            logger.addHandler(fh)
        return logger

    def train(self) -> dict[str, float]:
        """Run the training loop."""
        metrics = {}
        for episode in range(self.total_episodes):
            self.logger.set_step(episode)

            # Collect episode
            opponents = self.self_play.get_opponents(self.agent, self.baseline)
            data = self.self_play.collect_episode(self.agent, opponents, seed=episode)

            if self._move_logger is not None:
                names = {0: self.agent.agent_id}
                for step in data.get("trajectory", []):
                    idx = step.get("player_idx")
                    if idx not in names:
                        names[idx] = step.get("agent_name", f"opponent_{idx}")
                self._move_logger.log_game(
                    episode, names, data.get("trajectory", []),
                    data.get("winner"), seed=episode,
                    total_steps=data.get("total_steps"),
                )

            # Update agent
            update_metrics = self.agent.update(episode_data=data)
            if update_metrics:
                self.logger.log_scalars(update_metrics, episode)

            # Evaluate
            if (episode + 1) % self.eval_interval == 0:
                eval_result = evaluate_agents(
                    self.agent, self.baseline,
                    num_games=self.eval_games,
                    num_players=self.num_players,
                    seed=episode * 1000,
                )
                self.logger.log_scalars({
                    "eval/win_rate_vs_random": eval_result["a_win_rate"],
                }, episode)
                metrics["last_win_rate"] = eval_result["a_win_rate"]
                msg = f"Episode {episode+1}: win_rate={eval_result['a_win_rate']:.3f}"
                print(msg)
                self._file_logger.info(msg)

            # Checkpoint
            if (episode + 1) % self.checkpoint_interval == 0:
                path = self.checkpoint_dir / f"{self.agent.agent_id}_ep{episode+1}.pt"
                self.agent.save(path)

        # Save final checkpoint
        final_path = self.checkpoint_dir / f"{self.agent.agent_id}_final.pt"
        self.agent.save(final_path)
        msg = f"Saved final checkpoint to {final_path}"
        print(msg)
        self._file_logger.info(msg)

        # Always run a final evaluation so even short runs return metrics
        final_eval = evaluate_agents(
            self.agent, self.baseline,
            num_games=min(self.eval_games, max(10, self.total_episodes)),
            num_players=self.num_players,
            seed=self.total_episodes * 1000,
        )
        metrics["final_win_rate"] = final_eval["a_win_rate"]
        self.logger.log_scalars({
            "eval/final_win_rate_vs_random": final_eval["a_win_rate"],
        }, self.total_episodes)
        msg = (f"Final eval ({self.agent.agent_id}): "
               f"win_rate_vs_random={final_eval['a_win_rate']:.3f}")
        print(msg)
        self._file_logger.info(msg)

        self.logger.close()
        return metrics

    @staticmethod
    def load_config(path: str | Path) -> dict:
        with open(path) as f:
            return yaml.safe_load(f)
