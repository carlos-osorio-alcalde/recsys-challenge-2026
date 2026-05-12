from __future__ import annotations

import torch
from torch.utils.data import Dataset
from typing import Dict, List, Any


class RecommendationDataset(Dataset):
    """PyTorch dataset for query-response recommendation training.

    Expects pre-processed samples where text fields have already been encoded
    into Qwen3 0.6B embeddings, and all categorical fields have been encoded
    into integer indices via the provided label encoders.

    Each sample dict must contain:
        - query_emb:            np.ndarray   (text_dim,)
        - listener_goal_emb:    np.ndarray   (text_dim,)
        - user_cf_emb:          np.ndarray   (user_cf_dim,)
        - track_clap:           np.ndarray   (track_clap_dim,)
        - track_siglip:         np.ndarray   (track_siglip_dim,)
        - track_cf_bpr:         np.ndarray   (track_cf_bpr_dim,)
        - track_attributes:     np.ndarray   (track_attributes_dim,)
        - track_lyrics:         np.ndarray   (track_lyrics_dim,)
        - track_metadata:       np.ndarray   (track_metadata_dim,)
        - goal_category:        int
        - goal_specificity:     int
        - age:                  float  (normalised)
        - age_group:            int
        - gender:               int
        - country:              int
        - language:             int
        - musical_culture:      int
        - feedback:             int  (0 or 1)
    """

    def __init__(self, samples: List[Dict[str, Any]]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.samples[idx]

        return {
            # -- query tower inputs --
            "query_emb": torch.tensor(s["query_emb"], dtype=torch.float32),
            "listener_goal_emb": torch.tensor(s["listener_goal_emb"], dtype=torch.float32),
            "user_cf_emb": torch.tensor(s["user_cf_emb"], dtype=torch.float32),
            "goal_category": torch.tensor(s["goal_category"], dtype=torch.long),
            "goal_specificity": torch.tensor(s["goal_specificity"], dtype=torch.long),
            "age": torch.tensor(s["age"], dtype=torch.float32),
            "age_group": torch.tensor(s["age_group"], dtype=torch.long),
            "gender": torch.tensor(s["gender"], dtype=torch.long),
            "country": torch.tensor(s["country"], dtype=torch.long),
            "language": torch.tensor(s["language"], dtype=torch.long),
            "musical_culture": torch.tensor(s["musical_culture"], dtype=torch.long),
            # -- response tower inputs --
            "track_clap": torch.tensor(s["track_clap"], dtype=torch.float32),
            "track_siglip": torch.tensor(s["track_siglip"], dtype=torch.float32),
            "track_cf_bpr": torch.tensor(s["track_cf_bpr"], dtype=torch.float32),
            "track_attributes": torch.tensor(s["track_attributes"], dtype=torch.float32),
            "track_lyrics": torch.tensor(s["track_lyrics"], dtype=torch.float32),
            "track_metadata": torch.tensor(s["track_metadata"], dtype=torch.float32),
            # -- label --
            "feedback": torch.tensor(s["feedback"], dtype=torch.float32),
        }
