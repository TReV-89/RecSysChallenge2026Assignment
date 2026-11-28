"""Shared helpers for request-scoped ReAct tools."""

import json

from ..schemas import RetrievalResult

MODEL_CANDIDATE_PREVIEW = 12
MODEL_TAG_PREVIEW = 4


def summarize_candidates(result: RetrievalResult) -> list[dict]:
    """Bound the provider-visible preview while retaining full results locally."""
    return [
        {
            "track_id": candidate.track.track_id,
            "title": candidate.track.title,
            "artists": candidate.track.artists,
            "tags": candidate.track.tags[:MODEL_TAG_PREVIEW],
        }
        for candidate in result.candidates[:MODEL_CANDIDATE_PREVIEW]
    ]


def as_tool_content(value: list) -> str:
    """JSON-encode a tool's list result so it is always valid ToolMessage content.

    An empty Python list vacuously passes LangChain's "is this a list of
    content blocks" check (`all()` over zero items is `True`), so it is sent
    to the provider as an empty content array - which Groq (and other
    OpenAI-compatible APIs) reject outright. Returning a JSON string instead
    always yields valid, non-empty content, empty or not.
    """
    return json.dumps(value)
