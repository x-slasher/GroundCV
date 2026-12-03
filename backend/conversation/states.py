"""Conversation states (PLAN 7.1, R30, R54) with explicit allowed transitions."""

from __future__ import annotations

from enum import StrEnum


class State(StrEnum):
    WAIT_INPUT = "WAIT_INPUT"
    ANALYZING = "ANALYZING"
    SHOW_RESULT = "SHOW_RESULT"
    GAP_QA = "GAP_QA"
    PROPOSE_ADDITIONS = "PROPOSE_ADDITIONS"
    BUILDING = "BUILDING"
    DELIVERED = "DELIVERED"
    REVISING = "REVISING"
    PAUSED = "PAUSED"


S = State
ALLOWED: dict[State, set[State]] = {
    S.WAIT_INPUT: {S.WAIT_INPUT, S.ANALYZING},
    S.ANALYZING: {S.SHOW_RESULT, S.WAIT_INPUT, S.PAUSED},
    S.SHOW_RESULT: {
        S.GAP_QA,
        S.PROPOSE_ADDITIONS,
        S.BUILDING,
        S.ANALYZING,
        S.WAIT_INPUT,
        S.SHOW_RESULT,
    },
    S.GAP_QA: {S.GAP_QA, S.PROPOSE_ADDITIONS, S.BUILDING, S.ANALYZING, S.PAUSED, S.SHOW_RESULT},
    S.PROPOSE_ADDITIONS: {S.PROPOSE_ADDITIONS, S.BUILDING, S.GAP_QA, S.ANALYZING, S.PAUSED},
    S.BUILDING: {S.DELIVERED, S.PROPOSE_ADDITIONS, S.SHOW_RESULT, S.PAUSED, S.BUILDING},
    S.DELIVERED: {S.DELIVERED, S.REVISING, S.ANALYZING, S.BUILDING},
    S.REVISING: {S.REVISING, S.DELIVERED, S.PAUSED, S.BUILDING},
    S.PAUSED: set(State) - {S.PAUSED},
}


class BadTransition(Exception):
    pass


def check_transition(current: str, new: str) -> State:
    """The new state if the move is allowed; raises BadTransition otherwise."""
    a, b = State(current), State(new)
    if b not in ALLOWED[a]:
        raise BadTransition(f"{a} -> {b} is not allowed")
    return b
