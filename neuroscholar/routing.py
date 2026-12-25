"""Domain-aware routing: the planner labels the question, and the label picks the sources."""
from __future__ import annotations

# route -> are preprints searched? (clinical questions stick to the published literature)
ROUTES = {"clinical": False, "molecular": True, "cognitive": True, "computational": True, "general": True}
OFF_TOPIC_ROUTE = "off_topic"


def clean_route(value) -> str:
    v = str(value or "").strip().lower()
    return v if v in ROUTES or v == OFF_TOPIC_ROUTE else "general"
