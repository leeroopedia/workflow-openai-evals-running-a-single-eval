"""
Recording module - event logging and result persistence.

Recorders capture all events during an evaluation run (sampling calls,
match results, metrics) and write them to storage backends (local JSONL,
HTTP endpoints, etc.).
"""
