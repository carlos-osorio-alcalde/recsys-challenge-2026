"""Utilities for pre-computing Qwen3 0.6B text embeddings and building
the final sample dicts consumed by RecommendationDataset."""

from __future__ import annotations

import numpy as np
import torch
from typing import Dict, List, Any, Optional
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Qwen3 0.6B text encoder
# ---------------------------------------------------------------------------

class Qwen3TextEncoder:
    """Wraps Qwen/Qwen3-Embedding-0.6B for batched mean-pooling inference."""

    MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"

    def __init__(self, device: str = "cuda", max_length: int = 512) -> None:
        from transformers import AutoTokenizer, AutoModel

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
        self.model = AutoModel.from_pretrained(self.MODEL_NAME).to(self.device).eval()
        self.max_length = max_length

    @torch.no_grad()
    def encode(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        all_embs: List[np.ndarray] = []
        for i in tqdm(range(0, len(texts), batch_size), desc="Encoding texts"):
            batch_texts = texts[i:i + batch_size]
            tokens = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            outputs = self.model(**tokens)
            mask = tokens["attention_mask"].unsqueeze(-1).float()
            embs = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1)
            all_embs.append(embs.cpu().numpy())
        return np.concatenate(all_embs, axis=0)


# ---------------------------------------------------------------------------
# Label encoders for categorical features
# ---------------------------------------------------------------------------

class LabelEncoder:
    """Minimal label encoder that maps unseen values to an <UNK> index."""

    def __init__(self) -> None:
        self.token2idx: Dict[str, int] = {}

    def fit(self, values: List[str]) -> "LabelEncoder":
        unique = sorted(set(values))
        self.token2idx = {v: i + 1 for i, v in enumerate(unique)}  # 0 reserved for <UNK>
        return self

    def transform(self, value: str) -> int:
        return self.token2idx.get(value, 0)


# ---------------------------------------------------------------------------
# Sample builder: raw training dicts ──► model-ready dicts
# ---------------------------------------------------------------------------

def build_model_samples(
    raw_samples: List[Dict[str, Any]],
    track_embeddings: Dict[str, Any],
    user_embeddings: Dict[str, Any],
    text_encoder: Optional[Qwen3TextEncoder] = None,
    query_emb_cache: Optional[np.ndarray] = None,
    goal_emb_cache: Optional[np.ndarray] = None,
) -> tuple[List[Dict[str, Any]], Dict[str, LabelEncoder]]:
    """Convert raw training samples into model-ready feature dicts.

    Parameters
    ----------
    raw_samples : list of dicts from ``build_training_samples``
    track_embeddings : mapping ``{track_id: TrackEmbedding}``
    user_embeddings : mapping ``{user_id: UserEmbedding}``
    text_encoder : Qwen3TextEncoder (used only if caches are not provided)
    query_emb_cache : pre-computed query embeddings (N × D)
    goal_emb_cache : pre-computed listener-goal embeddings (N × D)

    Returns
    -------
    (samples, label_encoders)
        samples – list of dicts ready for ``RecommendationDataset``
        label_encoders – fitted encoders for categorical features
    """

    # -- Fit label encoders ------------------------------------------------
    encoders: Dict[str, LabelEncoder] = {}
    cat_fields = {
        "goal_category": [s["conversation_goal_category"] for s in raw_samples],
        "goal_specificity": [s["conversation_goal_specificity"] for s in raw_samples],
        "age_group": [s["user_metadata"]["age_group"] for s in raw_samples],
        "gender": [s["user_metadata"]["gender"] for s in raw_samples],
        "country": [s["user_metadata"]["country_code"] for s in raw_samples],
        "language": [s["user_metadata"]["preferred_language"] for s in raw_samples],
        "musical_culture": [s["user_metadata"]["preferred_musical_culture"] for s in raw_samples],
    }
    for name, values in cat_fields.items():
        encoders[name] = LabelEncoder().fit(values)

    # -- Encode text fields if needed --------------------------------------
    if query_emb_cache is None or goal_emb_cache is None:
        assert text_encoder is not None, "Provide text_encoder or pre-computed caches"
        queries = [s["query"] for s in raw_samples]
        goals = [s["conversation_goal_listener_goal"] for s in raw_samples]
        if query_emb_cache is None:
            query_emb_cache = text_encoder.encode(queries)
        if goal_emb_cache is None:
            goal_emb_cache = text_encoder.encode(goals)

    # -- Normalise age -----------------------------------------------------
    ages = np.array([s["user_metadata"]["age"] for s in raw_samples], dtype=np.float32)
    age_mean, age_std = ages.mean(), ages.std() + 1e-8

    # -- Build samples -----------------------------------------------------
    zero_user_emb: Optional[np.ndarray] = None
    zero_track: Optional[Dict[str, np.ndarray]] = None

    model_samples: List[Dict[str, Any]] = []
    for i, s in enumerate(raw_samples):
        track_id = s["recommendation"]
        user_id = s["user_id"]

        track = track_embeddings.get(track_id)
        if track is None:
            if zero_track is None:
                ref = next(iter(track_embeddings.values()))
                zero_track = {
                    k: np.zeros_like(np.asarray(v))
                    for k, v in vars(ref).items()
                }
            t_clap = zero_track["embedding_clap"]
            t_siglip = zero_track["embedding_siglip"]
            t_cf = zero_track["embedding_cf_bpr"]
            t_attr = zero_track["embeddng_attributes_qwen3"]
            t_lyrics = zero_track["embedding_lyrics"]
            t_meta = zero_track["embedding_metadata"]
        else:
            t_clap = np.asarray(track.embedding_clap)
            t_siglip = np.asarray(track.embedding_siglip)
            t_cf = np.asarray(track.embedding_cf_bpr)
            t_attr = np.asarray(track.embeddng_attributes_qwen3)
            t_lyrics = np.asarray(track.embedding_lyrics)
            t_meta = np.asarray(track.embedding_metadata)

        user = user_embeddings.get(user_id)
        if user is None:
            if zero_user_emb is None:
                ref_u = next(iter(user_embeddings.values()))
                zero_user_emb = np.zeros_like(np.asarray(ref_u.embedding))
            u_cf = zero_user_emb
        else:
            u_cf = np.asarray(user.embedding)

        meta = s["user_metadata"]
        model_samples.append({
            "query_emb": query_emb_cache[i],
            "listener_goal_emb": goal_emb_cache[i],
            "user_cf_emb": u_cf,
            "track_clap": t_clap,
            "track_siglip": t_siglip,
            "track_cf_bpr": t_cf,
            "track_attributes": t_attr,
            "track_lyrics": t_lyrics,
            "track_metadata": t_meta,
            "goal_category": encoders["goal_category"].transform(s["conversation_goal_category"]),
            "goal_specificity": encoders["goal_specificity"].transform(s["conversation_goal_specificity"]),
            "age": (meta["age"] - age_mean) / age_std,
            "age_group": encoders["age_group"].transform(meta["age_group"]),
            "gender": encoders["gender"].transform(meta["gender"]),
            "country": encoders["country"].transform(meta["country_code"]),
            "language": encoders["language"].transform(meta["preferred_language"]),
            "musical_culture": encoders["musical_culture"].transform(meta["preferred_musical_culture"]),
            "feedback": s["feedback"],
        })

    return model_samples, encoders
