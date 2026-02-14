"""
Event recording infrastructure for eval runs.

Recorders capture all events during an evaluation (model calls, match
results, metrics) and persist them for later analysis. The default
backend writes JSONL files, but HTTP and database backends are also
supported in the full evals framework.

In the OpenAI Evals codebase:
    evals/record.py - RecorderBase (L54-264), LocalRecorder (L316-372)

Each line in the JSONL output represents one event::

    {"run_id": "...", "event_id": 0, "type": "match", "data": {"correct": true, ...}}
    {"run_id": "...", "event_id": 1, "type": "sampling", "data": {"prompt": ..., "sampled": ...}}
    ...
    {"final_report": {"accuracy": 0.85}, "run_id": "..."}
"""

import datetime
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)


@dataclass
class Event:
    """A single recorded event from an eval run.

    In the source: evals/record.py:L43-52

    Attributes:
        run_id: The unique identifier for the eval run.
        event_id: Sequential event number within the run.
        sample_id: Identifier for the sample being evaluated.
        type: Event type (e.g. "match", "sampling", "metrics", "error").
        data: Event-specific payload.
        created_by: Username or system that created the event.
        created_at: ISO timestamp of event creation.
    """

    run_id: str
    event_id: int
    sample_id: str
    type: str
    data: Dict[str, Any]
    created_by: str = ""
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = datetime.datetime.now(datetime.timezone.utc).isoformat()


class RecorderBase:
    """Abstract base class for eval event recorders.

    Provides common event recording methods and manages event buffering.
    Subclasses implement _flush_events_internal() to write events to
    their specific backend (local file, HTTP, database, etc.).

    In the source: evals/record.py:L54-264

    Args:
        run_spec: The RunSpec for this eval run.
    """

    def __init__(self, run_spec: Any) -> None:
        self.run_spec = run_spec
        self.run_id = getattr(run_spec, "run_id", "unknown")
        self._events: List[Event] = []
        self._event_counter = 0
        self._current_sample_id = ""

    def _create_event(self, event_type: str, data: Dict[str, Any]) -> Event:
        """Create a new Event with auto-incrementing ID."""
        event = Event(
            run_id=self.run_id,
            event_id=self._event_counter,
            sample_id=self._current_sample_id,
            type=event_type,
            data=data,
        )
        self._event_counter += 1
        return event

    def record_event(self, event_type: str, data: Dict[str, Any]) -> None:
        """Record a generic event.

        Args:
            event_type: The type of event (e.g. "match", "sampling").
            data: Event payload dict.
        """
        event = self._create_event(event_type, data)
        self._events.append(event)

    def record_match(
        self,
        correct: bool,
        expected: Any,
        picked: Any,
        **extra: Any,
    ) -> None:
        """Record a match/mismatch event.

        Args:
            correct: Whether the model's output matched the expected answer.
            expected: The expected answer(s).
            picked: The model's actual output.
            **extra: Additional metadata.
        """
        data = {"correct": correct, "expected": expected, "picked": picked, **extra}
        self.record_event("match", data)

    def record_sampling(
        self,
        prompt: Any,
        sampled: str,
        **extra: Any,
    ) -> None:
        """Record a model sampling event.

        Args:
            prompt: The prompt sent to the model.
            sampled: The model's response text.
            **extra: Additional metadata (e.g. usage stats).
        """
        data = {"prompt": prompt, "sampled": sampled, **extra}
        self.record_event("sampling", data)

    def record_metrics(self, **kwargs: Any) -> None:
        """Record evaluation metrics.

        Args:
            **kwargs: Metric name-value pairs.
        """
        self.record_event("metrics", kwargs)

    def record_error(self, msg: str, error: Optional[Exception] = None, **kwargs: Any) -> None:
        """Record an error event.

        Args:
            msg: Error message.
            error: Optional exception object.
            **kwargs: Additional context.
        """
        data = {"message": msg, **kwargs}
        if error is not None:
            data["error_type"] = type(error).__name__
            data["error_detail"] = str(error)
        self.record_event("error", data)

    def record_raw(self, data: Any) -> None:
        """Record raw sample data."""
        self.record_event("raw_sample", {"data": data})

    def record_final_report(self, final_report: Any) -> None:
        """Record the final evaluation report.

        In the source: evals/record.py:L262-263

        Args:
            final_report: Dict of final metrics.
        """
        logger.info("Final report: %s", final_report)

    def get_events(self, event_type: Optional[str] = None) -> List[Event]:
        """Retrieve recorded events, optionally filtered by type.

        Args:
            event_type: If specified, only return events of this type.

        Returns:
            List of matching Event objects.
        """
        if event_type is None:
            return list(self._events)
        return [e for e in self._events if e.type == event_type]

    def get_metrics(self) -> List[Dict[str, Any]]:
        """Retrieve all recorded metrics events."""
        return [e.data for e in self.get_events("metrics")]


class LocalRecorder(RecorderBase):
    """Records events to a local JSONL file.

    This is the default recorder used by oaieval. It writes a JSONL file
    where the first line contains the run spec and subsequent lines contain
    events. The final line contains the aggregated report.

    In the source: evals/record.py:L316-372

    Args:
        log_path: Path to the output JSONL file.
        run_spec: The RunSpec for this eval run.
    """

    def __init__(self, log_path: str, run_spec: Any) -> None:
        super().__init__(run_spec)
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

        # Write spec as first line
        spec_data = {"spec": self._serialize_run_spec(run_spec)}
        with open(self.log_path, "w") as f:
            f.write(json.dumps(spec_data) + "\n")

        logger.info("Recording to %s", self.log_path)

    def _serialize_run_spec(self, run_spec: Any) -> dict:
        """Convert RunSpec to a JSON-serializable dict."""
        if hasattr(run_spec, "__dict__"):
            return {
                k: str(v) if isinstance(v, Path) else v
                for k, v in run_spec.__dict__.items()
            }
        return {"run_spec": str(run_spec)}

    def flush_events(self) -> None:
        """Write buffered events to the JSONL file."""
        if not self._events:
            return

        events_to_write = self._events[:]
        self._events.clear()

        with open(self.log_path, "a") as f:
            for event in events_to_write:
                line = {
                    "run_id": event.run_id,
                    "event_id": event.event_id,
                    "sample_id": event.sample_id,
                    "type": event.type,
                    "data": event.data,
                    "created_at": event.created_at,
                }
                f.write(json.dumps(line, default=str) + "\n")

    def record_final_report(self, final_report: Any) -> None:
        """Write the final report as the last line of the JSONL file.

        In the source: evals/record.py:L367-371

        Args:
            final_report: Dict of final metrics.
        """
        # Flush any pending events first
        self.flush_events()

        with open(self.log_path, "a") as f:
            line = {"final_report": final_report, "run_id": self.run_id}
            f.write(json.dumps(line, default=str) + "\n")

        logger.info("Final report written to %s", self.log_path)
        super().record_final_report(final_report)


class DummyRecorder(RecorderBase):
    """No-op recorder for dry runs.

    Records events in memory but does not persist them. Prints
    match results to the console with color coding.

    In the source: evals/record.py:L274-314
    """

    def record_match(self, correct: bool, expected: Any, picked: Any, **extra: Any) -> None:
        super().record_match(correct, expected, picked, **extra)
        status = "\033[92mCORRECT\033[0m" if correct else "\033[91mINCORRECT\033[0m"
        logger.info("[%s] expected=%s, picked=%s", status, expected, picked)

    def record_final_report(self, final_report: Any) -> None:
        logger.info("Dry run final report: %s", final_report)
