from __future__ import annotations

import torch
import torch.nn as nn
from typing import Dict

from .config import ModelConfig
from .towers import QueryTower, ResponseTower, MLPBlock


class SiameseRecommender(nn.Module):
    """Two-tower siamese model for recommendation feedback prediction.

    Architecture
    ────────────
    QueryTower   ──► query_repr  (tower_output_dim)
                                    ┐
                                    ├──► [query | response | query⊙response] ──► FusionMLP ──► σ ──► P(feedback=1)
                                    ┘
    ResponseTower ──► resp_repr  (tower_output_dim)
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.query_tower = QueryTower(cfg)
        self.response_tower = ResponseTower(cfg)

        td = cfg.tower_output_dim
        # concat + element-wise product → 3× tower_output_dim
        self.fusion = nn.Sequential(
            MLPBlock(3 * td, cfg.fusion_hidden_dim, cfg.fusion_hidden_dim, cfg.dropout),
            nn.Linear(cfg.fusion_hidden_dim, 1),
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        query_repr = self.query_tower(batch)
        response_repr = self.response_tower(batch)

        combined = torch.cat([
            query_repr,
            response_repr,
            query_repr * response_repr,
        ], dim=-1)

        logits = self.fusion(combined).squeeze(-1)
        return logits

    def predict_proba(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.sigmoid(self.forward(batch))
