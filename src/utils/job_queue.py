"""Thread-safe FIFO generation queue to prevent concurrent 3D/LLM OOM spikes on small VPS hosts."""

from __future__ import annotations

import threading
import time
from typing import Dict, Generator, List, Optional


class QueueTicket:
    """Handle for a single queued or active run inside :class:`GenerationQueue`."""

    def __init__(
        self,
        queue: "GenerationQueue",
        run_id: str,
        cancel_events: Optional[Dict[str, threading.Event]] = None,
    ) -> None:
        self._queue = queue
        self.run_id = run_id
        self._cancel_events = cancel_events or {}
        self._released = False

    def is_cancelled(self) -> bool:
        if not self._cancel_events:
            return False
        return all(ev.is_set() for ev in self._cancel_events.values())

    def wait_events(
        self,
        keepalive_interval: float = 3.0,
        poll_interval: float = 0.25,
    ) -> Generator[Optional[Dict[str, object]], None, bool]:
        """Yield queue-position dicts or ``None`` keepalives until active or cancelled.

        Returns ``True`` if the run acquired an execution slot, or ``False`` if cancelled
        before starting (releasing its queue slot automatically).
        """
        last_position: Optional[int] = None
        last_emit = time.monotonic()

        while True:
            if self.is_cancelled():
                self.release()
                return False

            state, position, active_count = self._queue.status_for(self.run_id)
            if state == "active":
                return True
            if state == "missing":
                return False

            now = time.monotonic()
            if position != last_position:
                last_position = position
                last_emit = now
                yield {
                    "type": "queued",
                    "run_id": self.run_id,
                    "position": position,
                    "ahead": max(0, position - 1),
                    "active": active_count,
                    "max_concurrent": self._queue.max_concurrent,
                }
            elif now - last_emit >= keepalive_interval:
                last_emit = now
                yield None

            self._queue.wait_change(timeout=poll_interval)

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._queue.release(self.run_id)

    def __enter__(self) -> "QueueTicket":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


class GenerationQueue:
    """In-process FIFO execution gate enforcing ``max_concurrent`` active runs."""

    def __init__(self, max_concurrent: int = 1) -> None:
        self._max_concurrent = max(1, int(max_concurrent))
        self._cond = threading.Condition()
        self._active: List[str] = []
        self._waiting: List[str] = []

    @property
    def max_concurrent(self) -> int:
        return self._max_concurrent

    def set_max_concurrent(self, value: int) -> None:
        with self._cond:
            self._max_concurrent = max(1, int(value))
            self._promote_locked()
            self._cond.notify_all()

    def _promote_locked(self) -> None:
        while len(self._active) < self._max_concurrent and self._waiting:
            next_id = self._waiting.pop(0)
            self._active.append(next_id)

    def enqueue(
        self,
        run_id: str,
        cancel_events: Optional[Dict[str, threading.Event]] = None,
    ) -> QueueTicket:
        with self._cond:
            if len(self._active) < self._max_concurrent and not self._waiting:
                self._active.append(run_id)
            else:
                self._waiting.append(run_id)
            self._cond.notify_all()
        return QueueTicket(self, run_id, cancel_events=cancel_events)

    def status_for(self, run_id: str) -> tuple[str, int, int]:
        """Return ``(state, 1-based queue_position_or_0, active_count)``."""
        with self._cond:
            if run_id in self._active:
                return ("active", 0, len(self._active))
            if run_id in self._waiting:
                return ("queued", self._waiting.index(run_id) + 1, len(self._active))
            return ("missing", 0, len(self._active))

    def wait_change(self, timeout: float = 0.25) -> None:
        with self._cond:
            self._cond.wait(timeout=timeout)

    def release(self, run_id: str) -> None:
        with self._cond:
            changed = False
            if run_id in self._active:
                self._active.remove(run_id)
                changed = True
            if run_id in self._waiting:
                self._waiting.remove(run_id)
                changed = True
            if changed:
                self._promote_locked()
                self._cond.notify_all()

    def snapshot(self) -> Dict[str, int]:
        with self._cond:
            return {
                "active": len(self._active),
                "queued": len(self._waiting),
                "max_concurrent": self._max_concurrent,
            }
