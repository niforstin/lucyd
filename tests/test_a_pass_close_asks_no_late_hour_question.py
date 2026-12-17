"""A maintenance pass's close no longer asks about an hour of tonight it wrote.

The late-hour re-ask was built after a single pass and rarely fired; patches
traced to one incident are what Anthropic's prompting guidance asks to review. The memory re-asks (listed neighbours, gone paths, the round's own
writes) and the diary's refresh check stay.
"""

from __future__ import annotations

import pipeline
from pipeline import MessagePipeline


def test_the_late_hour_reask_is_gone():
    assert not hasattr(MessagePipeline, "_late_hour_check")
    assert not hasattr(pipeline, "_LATE_HOUR_CUE")
    assert not hasattr(pipeline, "_late_hours_written")


def test_the_memory_reasks_stay():
    for name in (
        "_neighbours_check",
        "_gone_paths_check",
        "_round_neighbours_check",
        "_diary_refresh_check",
    ):
        assert hasattr(MessagePipeline, name)
