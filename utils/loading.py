"""Functions to load the HuggingFace datasets and convert them into typed
dataclass structures."""

from __future__ import annotations

import pandas as pd
from datasets import load_dataset
from typing import Dict, Tuple

from .dataclasses import TrackEmbedding, UserEmbedding


HF_CONVERSATIONS = "talkpl-ai/TalkPlayData-Challenge-Dataset"
HF_TRACK_EMBEDDINGS = "talkpl-ai/TalkPlayData-Challenge-Track-Embeddings"
HF_USER_EMBEDDINGS = "talkpl-ai/TalkPlayData-Challenge-User-Embeddings"


def load_conversation_dataframes() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load train/test conversation splits and return as pandas DataFrames."""
    ds = load_dataset(HF_CONVERSATIONS)
    df_train = ds["train"].to_pandas()
    df_test = ds["test"].to_pandas()
    return df_train, df_test


def load_track_embeddings(split: str = "all_tracks") -> Dict[str, TrackEmbedding]:
    """Load track embeddings and return a dict mapping track_id → TrackEmbedding."""
    ds = load_dataset(HF_TRACK_EMBEDDINGS)
    df = ds[split].to_pandas()
    track_map: Dict[str, TrackEmbedding] = {}
    for row in df.itertuples(index=False):
        track_map[row.track_id] = TrackEmbedding(
            embedding_clap=getattr(row, "audio-laion_clap"),
            embedding_siglip=getattr(row, "image-siglip2"),
            embedding_cf_bpr=getattr(row, "cf-bpr"),
            embeddng_attributes_qwen3=getattr(row, "attributes-qwen3_embedding_0.6b"),
            embedding_lyrics=getattr(row, "lyrics-qwen3_embedding_0.6b"),
            embedding_metadata=getattr(row, "metadata-qwen3_embedding_0.6b"),
        )
    return track_map


def load_user_embeddings(split: str = "train") -> Dict[str, UserEmbedding]:
    """Load user CF embeddings and return a dict mapping user_id → UserEmbedding."""
    ds = load_dataset(HF_USER_EMBEDDINGS)
    df = ds[split].to_pandas()
    user_map: Dict[str, UserEmbedding] = {}
    for row in df.itertuples(index=False):
        user_map[row.user_id] = UserEmbedding(
            embedding=getattr(row, "cf-bpr"),
        )
    return user_map
