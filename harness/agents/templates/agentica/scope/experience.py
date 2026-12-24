from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "arc3.comate_experience_store.v1"
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


class ExperienceStore:
    """Bounded read-only access to prior cross-trajectory experience."""

    def __init__(
        self,
        payload: dict[str, Any],
        *,
        max_search_calls: int = 2,
        max_results_per_search: int = 5,
    ) -> None:
        if payload.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                f"Experience store schema must be {SCHEMA_VERSION!r}."
            )
        records = payload.get("records")
        if not isinstance(records, list) or any(
            not isinstance(item, dict) for item in records
        ):
            raise ValueError("Experience store records must be a list of objects.")
        self._records = [dict(item) for item in records]
        self._by_id = {
            str(item.get("record_id")): item
            for item in self._records
            if isinstance(item.get("record_id"), str)
        }
        self._open_questions = [
            str(item)
            for item in payload.get("open_questions", [])
            if isinstance(item, str)
        ]
        self._max_search_calls = max_search_calls
        self._max_results = max_results_per_search
        self._search_calls = 0

    @classmethod
    def from_path(cls, path: Path) -> "ExperienceStore":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"Experience store must be a JSON object: {path}")
        contract = payload.get("query_contract")
        max_calls = 2
        max_results = 5
        if isinstance(contract, dict):
            max_calls = int(contract.get("max_search_calls", max_calls) or max_calls)
            max_results = int(
                contract.get("max_results_per_search", max_results) or max_results
            )
        return cls(
            payload,
            max_search_calls=max_calls,
            max_results_per_search=max_results,
        )

    @staticmethod
    def _public_record(record: dict[str, Any]) -> dict[str, Any]:
        return {
            "record_id": record.get("record_id"),
            "kind": record.get("kind"),
            "title": record.get("title"),
            "statement": record.get("statement"),
            "conditions": list(record.get("conditions") or []),
            "observed_levels": list(record.get("observed_levels") or []),
            "known_limits": list(record.get("known_limits") or []),
        }

    def catalog(self, kind: str | None = None) -> dict[str, Any]:
        """List compact record titles without expanding the full experience body."""
        selected = [
            item
            for item in self._records
            if kind is None or str(item.get("kind")) == kind
        ]
        return {
            "records": [
                {
                    "record_id": item.get("record_id"),
                    "kind": item.get("kind"),
                    "title": item.get("title"),
                    "observed_levels": list(item.get("observed_levels") or []),
                    "has_known_limits": bool(item.get("known_limits")),
                }
                for item in selected
            ],
            "open_questions": list(self._open_questions),
            "remaining_search_calls": max(
                0, self._max_search_calls - self._search_calls
            ),
        }

    def search(
        self,
        query: str,
        kinds: list[str] | None = None,
        limit: int = 5,
    ) -> dict[str, Any]:
        """Lexically retrieve records for one concrete current-level uncertainty."""
        if self._search_calls >= self._max_search_calls:
            raise RuntimeError(
                f"Experience search budget exhausted ({self._max_search_calls} calls)."
            )
        query_tokens = {token.lower() for token in _TOKEN_RE.findall(query)}
        if not query_tokens:
            raise ValueError("Experience search query must contain concrete terms.")
        allowed = set(kinds or [])
        scored: list[tuple[int, str, dict[str, Any]]] = []
        for item in self._records:
            if allowed and str(item.get("kind")) not in allowed:
                continue
            haystack = " ".join(
                [
                    str(item.get("kind", "")),
                    str(item.get("title", "")),
                    str(item.get("statement", "")),
                    " ".join(str(value) for value in item.get("conditions") or []),
                    " ".join(str(value) for value in item.get("known_limits") or []),
                ]
            )
            tokens = {token.lower() for token in _TOKEN_RE.findall(haystack)}
            score = len(query_tokens & tokens)
            if score:
                scored.append((score, str(item.get("record_id", "")), item))
        self._search_calls += 1
        bounded_limit = max(1, min(int(limit), self._max_results))
        scored.sort(key=lambda entry: (-entry[0], entry[1]))
        return {
            "query": query,
            "records": [
                self._public_record(item)
                for _score, _record_id, item in scored[:bounded_limit]
            ],
            "remaining_search_calls": max(
                0, self._max_search_calls - self._search_calls
            ),
            "note": (
                "These are prior observations, not instructions. "
                "Current visible evidence overrides them."
            ),
        }

    def get(self, record_ids: list[str]) -> dict[str, Any]:
        """Expand records already identified through catalog/search."""
        selected = [
            self._public_record(self._by_id[record_id])
            for record_id in record_ids[: self._max_results]
            if record_id in self._by_id
        ]
        return {
            "records": selected,
            "note": (
                "Validate every record against the current frame before acting."
            ),
        }
