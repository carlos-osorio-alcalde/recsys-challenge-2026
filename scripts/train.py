#!/usr/bin/env python
"""End-to-end pipeline: load data → build samples → encode text → train model.

Usage
-----
    python -m scripts.train                 # defaults
    python -m scripts.train --epochs 10 --batch-size 128 --device mps
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.loading import (
    load_conversation_dataframes,
    load_track_embeddings,
    load_user_embeddings,
)
from utils.samples import build_training_samples
from model.config import ModelConfig, TrainConfig, EmbeddingDims, VocabSizes
from model.embeddings import Qwen3TextEncoder, build_model_samples
from model.dataset import RecommendationDataset
from model.train import train


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train SiameseRecommender")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "checkpoints"),
    )
    p.add_argument(
        "--text-emb-cache",
        type=str,
        default=None,
        help="Path to .npz with pre-computed query_emb / goal_emb arrays",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load raw data from HuggingFace
    # ------------------------------------------------------------------
    print("Loading conversation data...")
    t0 = time.time()
    df_train, _ = load_conversation_dataframes()
    print(f"  -> {len(df_train)} conversations loaded in {time.time() - t0:.1f}s")

    print("Loading track embeddings...")
    t0 = time.time()
    track_embeddings = load_track_embeddings()
    print(f"  -> {len(track_embeddings)} tracks loaded in {time.time() - t0:.1f}s")

    print("Loading user embeddings...")
    t0 = time.time()
    user_embeddings = load_user_embeddings()
    print(f"  -> {len(user_embeddings)} users loaded in {time.time() - t0:.1f}s")

    # ------------------------------------------------------------------
    # 2. Build raw training samples from conversations
    # ------------------------------------------------------------------
    print("Building raw training samples...")
    t0 = time.time()
    raw_samples = build_training_samples(df_train)
    print(f"  -> {len(raw_samples)} samples in {time.time() - t0:.1f}s")

    # ------------------------------------------------------------------
    # 3. Encode text fields (or load from cache)
    # ------------------------------------------------------------------
    query_emb_cache = None
    goal_emb_cache = None
    text_encoder = None

    if args.text_emb_cache and Path(args.text_emb_cache).exists():
        print(f"Loading cached text embeddings from {args.text_emb_cache}")
        cached = np.load(args.text_emb_cache)
        query_emb_cache = cached["query_emb"]
        goal_emb_cache = cached["goal_emb"]
    else:
        print("Encoding text fields with Qwen3 0.6B (this may take a while)...")
        text_encoder = Qwen3TextEncoder(device=args.device)

        queries = [s["query"] for s in raw_samples]
        goals = [s["conversation_goal_listener_goal"] for s in raw_samples]

        t0 = time.time()
        query_emb_cache = text_encoder.encode(queries)
        goal_emb_cache = text_encoder.encode(goals)
        print(f"  -> encoded in {time.time() - t0:.1f}s")

        cache_path = output_dir / "text_emb_cache.npz"
        np.savez(cache_path, query_emb=query_emb_cache, goal_emb=goal_emb_cache)
        print(f"  -> cached to {cache_path}")

        del text_encoder

    # ------------------------------------------------------------------
    # 4. Build model-ready samples
    # ------------------------------------------------------------------
    print("Building model-ready samples...")
    t0 = time.time()
    model_samples, label_encoders = build_model_samples(
        raw_samples=raw_samples,
        track_embeddings=track_embeddings,
        user_embeddings=user_embeddings,
        query_emb_cache=query_emb_cache,
        goal_emb_cache=goal_emb_cache,
    )
    print(f"  -> {len(model_samples)} model samples in {time.time() - t0:.1f}s")

    # ------------------------------------------------------------------
    # 5. Infer actual embedding dimensions from the data
    # ------------------------------------------------------------------
    ref = model_samples[0]
    embedding_dims = EmbeddingDims(
        text=len(ref["query_emb"]),
        track_clap=len(ref["track_clap"]),
        track_siglip=len(ref["track_siglip"]),
        track_cf_bpr=len(ref["track_cf_bpr"]),
        track_attributes_qwen3=len(ref["track_attributes"]),
        track_lyrics=len(ref["track_lyrics"]),
        track_metadata=len(ref["track_metadata"]),
        user_cf=len(ref["user_cf_emb"]),
    )
    vocab_sizes = VocabSizes(
        goal_category=len(label_encoders["goal_category"].token2idx) + 1,
        goal_specificity=len(label_encoders["goal_specificity"].token2idx) + 1,
        age_group=len(label_encoders["age_group"].token2idx) + 1,
        gender=len(label_encoders["gender"].token2idx) + 1,
        country=len(label_encoders["country"].token2idx) + 1,
        language=len(label_encoders["language"].token2idx) + 1,
        musical_culture=len(label_encoders["musical_culture"].token2idx) + 1,
    )

    print(f"  Embedding dims: {embedding_dims}")
    print(f"  Vocab sizes:    {vocab_sizes}")

    # ------------------------------------------------------------------
    # 6. Create configs & dataset, then train
    # ------------------------------------------------------------------
    model_cfg = ModelConfig(embedding_dims=embedding_dims, vocab_sizes=vocab_sizes)
    train_cfg = TrainConfig(
        learning_rate=args.lr,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        seed=args.seed,
        device=args.device,
        num_workers=args.num_workers,
    )

    dataset = RecommendationDataset(model_samples)
    print(f"\nStarting training ({len(dataset)} samples, {args.epochs} epochs)...\n")

    model = train(model_cfg, train_cfg, dataset)

    # ------------------------------------------------------------------
    # 7. Save checkpoint & label encoders
    # ------------------------------------------------------------------
    import torch

    ckpt_path = output_dir / "siamese_recommender.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model_cfg,
            "train_config": train_cfg,
        },
        ckpt_path,
    )
    print(f"\nModel saved to {ckpt_path}")

    enc_path = output_dir / "label_encoders.json"
    enc_data = {
        name: enc.token2idx for name, enc in label_encoders.items()
    }
    enc_path.write_text(json.dumps(enc_data, indent=2))
    print(f"Label encoders saved to {enc_path}")


if __name__ == "__main__":
    main()
