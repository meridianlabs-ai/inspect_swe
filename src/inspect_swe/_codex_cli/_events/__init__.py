"""Codex event conversion.

The names exported here are the surface for importers of Codex rollout files
(``$CODEX_HOME/sessions``), such as inspect_scout's ``codex`` source: the
caller owns the disk layout and reads raw JSONL lines; this package owns the
line format and its conversion to Inspect events. The live bridge path
(``consumer``, ``detection``) is internal to ``codex_cli()``.
"""

from ..._util.events import sum_model_tokens
from .rollout import ChildThreadLoader, process_rollout_events, review_thread_ids
from .rollout_models import (
    RolloutEvent,
    SessionMetaEvent,
    ThreadKind,
    first_model,
    history_prefix,
    parse_rollout_events,
    parse_session_meta,
)

__all__ = [
    "ChildThreadLoader",
    "RolloutEvent",
    "SessionMetaEvent",
    "ThreadKind",
    "first_model",
    "history_prefix",
    "parse_rollout_events",
    "parse_session_meta",
    "process_rollout_events",
    "review_thread_ids",
    "sum_model_tokens",
]
