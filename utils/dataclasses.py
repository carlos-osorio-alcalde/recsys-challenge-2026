from dataclasses import dataclass
from typing import Literal, List


@dataclass
class TurnConversation:
    content: str
    role: Literal["music", "user", "assistant"]
    thought: str
    turn_number: int


@dataclass
class Conversation:
    session_id: str
    turns: List[TurnConversation]


@dataclass
class GoalProgressAssessmentTurn:
    turn_number: int
    goal_progress_assessment: Literal[
        "MOVES_TOWARD_GOAL", "DOES_NOT_MOVE_TOWARD_GOAL"
    ]


@dataclass
class GoalProgressAssessment:
    session_id: str
    assessments: List[GoalProgressAssessmentTurn]


@dataclass
class UserMetadata:
    user_id: str
    age: int
    age_group: str
    country_name: str
    country_code: str
    gender: str
    preferred_language: str
    preferred_musical_culture: str
    user_split: str


@dataclass
class ConversationGoal:
    category: str
    listener_goal: str
    specificity: str


@dataclass
class TrackEmbedding:
    embedding_clap: List[float]
    embedding_siglip: List[float]
    embedding_cf_bpr: List[float]
    embeddng_attributes_qwen3: List[float]
    embedding_lyrics: List[float]
    embedding_metadata: List[float]


@dataclass
class UserEmbedding:
    embedding: List[float]
