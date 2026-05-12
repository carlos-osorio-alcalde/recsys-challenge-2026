from __future__ import annotations

import torch
import torch.nn as nn
from typing import Dict

from .config import ModelConfig


class ProjectionBlock(nn.Module):
    """Linear projection with LayerNorm, GELU, and dropout."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPBlock(nn.Module):
    """Two-layer MLP with residual connection."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.residual = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.norm1(self.fc1(x))))
        h = self.drop(self.norm2(self.fc2(h)))
        return h + self.residual(x)


class QueryTower(nn.Module):
    """Encodes query-side features into a fixed-size representation.

    Inputs: query text embedding, listener goal text embedding, user CF
    embedding, and categorical/numeric user metadata.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        dims = cfg.embedding_dims
        vocab = cfg.vocab_sizes
        p = cfg.projection_dim
        cd = cfg.categorical_dim
        drop = cfg.dropout

        # Continuous embedding projections
        self.proj_query = ProjectionBlock(dims.text, p, drop)
        self.proj_goal = ProjectionBlock(dims.text, p, drop)
        self.proj_user_cf = ProjectionBlock(dims.user_cf, p, drop)

        # Categorical embeddings
        self.emb_goal_cat = nn.Embedding(vocab.goal_category, cd)
        self.emb_goal_spec = nn.Embedding(vocab.goal_specificity, cd)
        self.emb_age_group = nn.Embedding(vocab.age_group, cd)
        self.emb_gender = nn.Embedding(vocab.gender, cd)
        self.emb_country = nn.Embedding(vocab.country, cd)
        self.emb_language = nn.Embedding(vocab.language, cd)
        self.emb_music_culture = nn.Embedding(vocab.musical_culture, cd)

        # age (1 scalar) + 3 projected continuous + 7 categorical embeddings
        concat_dim = 3 * p + 7 * cd + 1

        self.mlp = MLPBlock(concat_dim, cfg.tower_hidden_dim, cfg.tower_output_dim, drop)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        q = self.proj_query(batch["query_emb"])
        g = self.proj_goal(batch["listener_goal_emb"])
        u = self.proj_user_cf(batch["user_cf_emb"])

        cats = torch.cat([
            self.emb_goal_cat(batch["goal_category"]),
            self.emb_goal_spec(batch["goal_specificity"]),
            self.emb_age_group(batch["age_group"]),
            self.emb_gender(batch["gender"]),
            self.emb_country(batch["country"]),
            self.emb_language(batch["language"]),
            self.emb_music_culture(batch["musical_culture"]),
        ], dim=-1)

        age = batch["age"].unsqueeze(-1) if batch["age"].dim() == 1 else batch["age"]

        x = torch.cat([q, g, u, cats, age], dim=-1)
        return self.mlp(x)


class ResponseTower(nn.Module):
    """Encodes response-side features (6 track embeddings) into a fixed-size
    representation."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        dims = cfg.embedding_dims
        p = cfg.projection_dim
        drop = cfg.dropout

        self.proj_clap = ProjectionBlock(dims.track_clap, p, drop)
        self.proj_siglip = ProjectionBlock(dims.track_siglip, p, drop)
        self.proj_cf_bpr = ProjectionBlock(dims.track_cf_bpr, p, drop)
        self.proj_attributes = ProjectionBlock(dims.track_attributes_qwen3, p, drop)
        self.proj_lyrics = ProjectionBlock(dims.track_lyrics, p, drop)
        self.proj_metadata = ProjectionBlock(dims.track_metadata, p, drop)

        concat_dim = 6 * p
        self.mlp = MLPBlock(concat_dim, cfg.tower_hidden_dim, cfg.tower_output_dim, drop)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        parts = [
            self.proj_clap(batch["track_clap"]),
            self.proj_siglip(batch["track_siglip"]),
            self.proj_cf_bpr(batch["track_cf_bpr"]),
            self.proj_attributes(batch["track_attributes"]),
            self.proj_lyrics(batch["track_lyrics"]),
            self.proj_metadata(batch["track_metadata"]),
        ]
        x = torch.cat(parts, dim=-1)
        return self.mlp(x)
