from dataclasses import dataclass, field


@dataclass
class EmbeddingDims:
    """Dimensions for each pre-computed embedding type."""

    # Text embeddings (Qwen3 0.6B)
    text: int = 1024

    # Track embeddings
    track_clap: int = 512
    track_siglip: int = 1152
    track_cf_bpr: int = 128
    track_attributes_qwen3: int = 1024
    track_lyrics: int = 1024
    track_metadata: int = 1024

    # User CF embedding
    user_cf: int = 128


@dataclass
class VocabSizes:
    """Vocabulary sizes for categorical features."""

    goal_category: int = 12       # 11 levels + unknown
    goal_specificity: int = 5     # e.g. LL, LH, HL, HH + unknown
    age_group: int = 10
    gender: int = 5
    country: int = 250
    language: int = 30
    musical_culture: int = 30


@dataclass
class ModelConfig:
    embedding_dims: EmbeddingDims = field(default_factory=EmbeddingDims)
    vocab_sizes: VocabSizes = field(default_factory=VocabSizes)

    # Projection size for each individual embedding before concatenation
    projection_dim: int = 128

    # Categorical embedding dimension
    categorical_dim: int = 16

    # Tower output dimension (final representation size for each tower)
    tower_hidden_dim: int = 256
    tower_output_dim: int = 128

    # Fusion MLP dimensions
    fusion_hidden_dim: int = 256

    dropout: float = 0.1


@dataclass
class TrainConfig:
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    num_epochs: int = 20
    warmup_ratio: float = 0.1
    seed: int = 42
    device: str = "cuda"
    num_workers: int = 4
    eval_fraction: float = 0.1
