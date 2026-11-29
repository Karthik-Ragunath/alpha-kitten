"""Neural network backbones for RL agents."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TransformerBackbone(nn.Module):
    """Split obs into segments, project, run self-attention.

    Input: 512-dim observation
    Split into 8 segments of 64 dims each
    Project to d_model=256
    2-layer self-attention with 4 heads
    Output: 256-dim feature vector
    """

    def __init__(
        self,
        obs_dim: int = 512,
        num_segments: int = 8,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.num_segments = num_segments
        self.segment_dim = obs_dim // num_segments
        self.d_model = d_model

        # Project each segment to d_model
        self.segment_proj = nn.Linear(self.segment_dim, d_model)

        # Positional encoding (learnable)
        self.pos_embedding = nn.Parameter(torch.randn(1, num_segments, d_model) * 0.02)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.output_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, 512) -> (batch, 256)"""
        batch_size = x.shape[0]

        # Split into segments: (batch, 8, 64)
        segments = x.view(batch_size, self.num_segments, self.segment_dim)

        # Project: (batch, 8, 256)
        tokens = self.segment_proj(segments) + self.pos_embedding

        # Transformer: (batch, 8, 256)
        features = self.transformer(tokens)

        # Pool: mean over sequence dim -> (batch, 256)
        output = features.mean(dim=1)
        return self.output_norm(output)


class MaskedPolicyHead(nn.Module):
    """Policy head with action masking."""

    def __init__(self, feature_dim: int = 256, num_actions: int = 186):
        super().__init__()
        self.fc = nn.Linear(feature_dim, num_actions)

    def forward(self, features: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
        """Returns log-probabilities with illegal actions masked to -inf."""
        logits = self.fc(features)
        mask_bool = action_mask.bool()
        logits = logits.masked_fill(~mask_bool, float("-inf"))
        # Safety: if all actions masked, fall back to uniform over all actions
        all_masked = ~mask_bool.any(dim=-1, keepdim=True)
        if all_masked.any():
            logits = torch.where(all_masked.expand_as(logits), torch.zeros_like(logits), logits)
        return F.log_softmax(logits, dim=-1)

    def get_logits(self, features: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
        """Returns raw masked logits."""
        logits = self.fc(features)
        mask_bool = action_mask.bool()
        logits = logits.masked_fill(~mask_bool, float("-inf"))
        # Safety: if all actions masked, fall back to uniform
        all_masked = ~mask_bool.any(dim=-1, keepdim=True)
        if all_masked.any():
            logits = torch.where(all_masked.expand_as(logits), torch.zeros_like(logits), logits)
        return logits


class ValueHead(nn.Module):
    """Value function head."""

    def __init__(self, feature_dim: int = 256):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Returns scalar value estimate."""
        return self.fc(features).squeeze(-1)


class ActorCriticNetwork(nn.Module):
    """Combined actor-critic network with shared backbone."""

    def __init__(
        self,
        obs_dim: int = 512,
        num_actions: int = 186,
        d_model: int = 256,
    ):
        super().__init__()
        self.backbone = TransformerBackbone(obs_dim=obs_dim, d_model=d_model)
        self.policy_head = MaskedPolicyHead(d_model, num_actions)
        self.value_head = ValueHead(d_model)

    def forward(self, obs: torch.Tensor, action_mask: torch.Tensor):
        features = self.backbone(obs)
        log_probs = self.policy_head(features, action_mask)
        value = self.value_head(features)
        return log_probs, value

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        features = self.backbone(obs)
        return self.value_head(features)

    def get_policy(self, obs: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
        features = self.backbone(obs)
        return self.policy_head(features, action_mask)
