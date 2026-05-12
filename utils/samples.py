"""Build raw training samples from conversation DataFrames."""

from __future__ import annotations

import pandas as pd
from typing import Dict, List

from .dataclasses import (
    Conversation,
    ConversationGoal,
    GoalProgressAssessment,
    GoalProgressAssessmentTurn,
    TurnConversation,
    UserMetadata,
)

MAP_LABELS: Dict[str, int] = {
    "MOVES_TOWARD_GOAL": 1,
    "DOES_NOT_MOVE_TOWARD_GOAL": 0,
}


def parse_training_sample(
    user_metadata: UserMetadata,
    conversation: Conversation,
    conversation_goal: ConversationGoal,
    goal_progress_assessments: GoalProgressAssessment,
) -> List[Dict]:
    """Return training samples for a single conversation.

    Logic per turn *N*:
      - **query** – the user content at turn N
      - **recommendation** – the music-role content (track id) at turn N
      - **feedback** – ``goal_progress_assessment`` from turn N+1
    """
    feedback_by_turn = {
        gpa.turn_number: gpa.goal_progress_assessment
        for gpa in goal_progress_assessments.assessments
    }

    turns_by_number: Dict[int, List[TurnConversation]] = {}
    for turn in conversation.turns:
        turns_by_number.setdefault(turn.turn_number, []).append(turn)

    samples: List[Dict] = []
    user_contents: List[str] = []

    for turn_num in sorted(turns_by_number.keys()):
        turns = turns_by_number[turn_num]

        user_turn = next((t for t in turns if t.role == "user"), None)
        music_turn = next((t for t in turns if t.role == "music"), None)

        if user_turn:
            user_contents.append(user_turn.content)

        feedback = feedback_by_turn.get(turn_num + 1)

        if music_turn and feedback is not None:
            samples.append({
                "user_id": user_metadata.user_id,
                "conversation_goal_category": conversation_goal.category,
                "conversation_goal_listener_goal": conversation_goal.listener_goal,
                "conversation_goal_specificity": conversation_goal.specificity,
                "user_metadata": {
                    "age": user_metadata.age,
                    "age_group": user_metadata.age_group,
                    "country_name": user_metadata.country_name,
                    "country_code": user_metadata.country_code,
                    "gender": user_metadata.gender,
                    "preferred_language": user_metadata.preferred_language,
                    "preferred_musical_culture": user_metadata.preferred_musical_culture,
                },
                "query": user_contents[-1],
                "recommendation": music_turn.content,
                "feedback": MAP_LABELS[feedback],
            })

    return samples


def build_training_samples(df: pd.DataFrame) -> List[Dict]:
    """Walk every row in *df* and return a flat list of training-sample dicts."""
    all_samples: List[Dict] = []
    for row in df.itertuples(index=False):
        session_id = row.session_id
        conversation = Conversation(
            session_id=session_id,
            turns=[TurnConversation(**turn) for turn in row.conversations],
        )
        goal_progress_assessments = GoalProgressAssessment(
            session_id=session_id,
            assessments=[
                GoalProgressAssessmentTurn(**gpa)
                for gpa in row.goal_progress_assessments
            ],
        )
        user_metadata = UserMetadata(**row.user_profile)
        conversation_goal = ConversationGoal(**row.conversation_goal)
        samples = parse_training_sample(
            user_metadata, conversation, conversation_goal, goal_progress_assessments,
        )
        all_samples.extend(samples)
    return all_samples
