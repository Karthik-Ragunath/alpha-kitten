"""Elastic Weight Consolidation (EWC) for continual learning."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class EWC:
    """Elastic Weight Consolidation.

    Computes Fisher Information Matrix after training against each opponent.
    Penalizes changing important parameters during subsequent training.
    """

    def __init__(self, model: nn.Module, ewc_lambda: float = 1000.0):
        self.model = model
        self.ewc_lambda = ewc_lambda
        self._fisher: dict[str, torch.Tensor] = {}
        self._optimal_params: dict[str, torch.Tensor] = {}
        self._task_count = 0

    def compute_fisher(
        self,
        data_loader: list[dict[str, torch.Tensor]],
        device: torch.device = torch.device("cpu"),
        chunk_size: int = 32,
    ) -> None:
        """Compute Fisher Information Matrix from data.

        Uses empirical Fisher: E[grad log p(a|s)^2]. Fisher requires
        per-sample gradients (squaring the batch-mean gradient would
        underestimate it), so each sample gets its own backward pass.
        The forward pass is chunked so each backward only traverses a
        chunk-sized graph instead of the full batch graph, which keeps
        the cost linear in batch size rather than quadratic.
        """
        self.model.eval()
        fisher = {n: torch.zeros_like(p) for n, p in self.model.named_parameters() if p.requires_grad}

        total_samples = 0
        for batch in data_loader:
            all_obs = batch["obs"].to(device)
            all_actions = batch["actions"].to(device)
            all_masks = batch["action_masks"].to(device)

            for start in range(0, all_obs.shape[0], chunk_size):
                obs = all_obs[start:start + chunk_size]
                actions = all_actions[start:start + chunk_size]
                masks = all_masks[start:start + chunk_size]

                self.model.zero_grad()
                try:
                    output = self.model(obs, masks)
                except TypeError:
                    output = self.model(obs)

                # Handle different model output formats
                if isinstance(output, tuple):
                    logits = output[0]
                else:
                    logits = output

                # If logits need masking (no-op when the model already applied a mask)
                if masks is not None and logits.shape[-1] == masks.shape[-1]:
                    logits = logits.masked_fill(~masks.bool(), float("-inf"))

                log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
                action_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)

                for idx in range(obs.shape[0]):
                    self.model.zero_grad()
                    action_log_probs[idx].backward(retain_graph=(idx < obs.shape[0] - 1))
                    for n, p in self.model.named_parameters():
                        if p.requires_grad and p.grad is not None:
                            fisher[n] += p.grad.data.pow(2)

                total_samples += obs.shape[0]

        # Average
        for n in fisher:
            fisher[n] /= max(total_samples, 1)

        # Accumulate with previous tasks
        if self._task_count == 0:
            self._fisher = fisher
        else:
            for n in fisher:
                self._fisher[n] = (self._fisher[n] * self._task_count + fisher[n]) / (self._task_count + 1)

        # Store optimal parameters
        self._optimal_params = {n: p.data.clone() for n, p in self.model.named_parameters() if p.requires_grad}
        self._task_count += 1
        self.model.train()

    def penalty(self) -> torch.Tensor:
        """Compute EWC penalty loss."""
        model_device = next(self.model.parameters()).device
        if not self._fisher or not self._optimal_params:
            # Keep the zero on the model's device so `loss + penalty` doesn't
            # mix devices when training on GPU before the first Fisher pass.
            return torch.tensor(0.0, device=model_device)

        loss = torch.tensor(0.0, device=model_device)
        for n, p in self.model.named_parameters():
            if n in self._fisher and p.requires_grad:
                loss += (self._fisher[n].to(p.device) * (p - self._optimal_params[n].to(p.device)).pow(2)).sum()

        return self.ewc_lambda * loss

    @property
    def has_fisher(self) -> bool:
        return len(self._fisher) > 0


class ExperienceReplay:
    """Reservoir-sampled experience replay for continual learning.

    Maintains a buffer with 70% current / 30% historical split.
    """

    def __init__(self, capacity: int = 10000, replay_ratio: float = 0.3):
        self.capacity = capacity
        self.replay_ratio = replay_ratio
        self._current: list[dict] = []
        self._historical: list[dict] = []
        self._hist_count = 0

    def add_current(self, samples: list[dict]) -> None:
        """Add samples from current opponent."""
        self._current.extend(samples)
        max_current = int(self.capacity * (1 - self.replay_ratio))
        if len(self._current) > max_current:
            self._current = self._current[-max_current:]

    def archive_current(self) -> None:
        """Move current samples to historical buffer (reservoir sampling)."""
        max_hist = int(self.capacity * self.replay_ratio)
        for sample in self._current:
            self._hist_count += 1
            if len(self._historical) < max_hist:
                self._historical.append(sample)
            else:
                idx = np.random.randint(0, self._hist_count)
                if idx < max_hist:
                    self._historical[idx] = sample
        self._current = []

    def sample(self, batch_size: int) -> list[dict]:
        """Sample with replay ratio."""
        n_hist = min(int(batch_size * self.replay_ratio), len(self._historical))
        n_current = min(batch_size - n_hist, len(self._current))

        samples = []
        if n_current > 0 and self._current:
            indices = np.random.choice(len(self._current), n_current, replace=False)
            samples.extend([self._current[i] for i in indices])
        if n_hist > 0 and self._historical:
            indices = np.random.choice(len(self._historical), n_hist, replace=False)
            samples.extend([self._historical[i] for i in indices])

        return samples

    @property
    def size(self) -> int:
        return len(self._current) + len(self._historical)
