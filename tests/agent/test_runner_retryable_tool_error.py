"""The post-tool-error nudge must not fire on numbers inside successful results."""

from __future__ import annotations

import pytest

from nanobot.agent.runner_signatures import _looks_like_retryable_tool_error


@pytest.mark.parametrize(
    "content",
    [
        "Error: HTTP 429 Too Many Requests",
        "upstream returned 503",
        "Bad gateway (502)",
        "status=429",
        "Error: Command timed out after 30 seconds",
        "Cannot spawn subagent: concurrency limit reached",
    ],
)
def test_transient_errors_are_retryable(content: str) -> None:
    assert _looks_like_retryable_tool_error(content)


@pytest.mark.parametrize(
    "content",
    [
        # Generated artifact ids and timestamps used to match "429"/"503"/"502".
        '{"artifacts": [{"id": "img_7a4291c0be12", "path": "/m/img_7a4291c0be12.png"}]}',
        '{"created_at": "2026-12-14T15:45:43.503118-03:00"}',
        "commit 9f5021ab merged",
        "order 14290 shipped",
        "Goal already completed.",
    ],
)
def test_ids_and_timestamps_are_not_retryable(content: str) -> None:
    assert not _looks_like_retryable_tool_error(content)


def test_non_string_content_is_not_retryable() -> None:
    assert not _looks_like_retryable_tool_error([{"type": "text", "text": "429"}])
