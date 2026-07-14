"""Unit test for app/pipeline.py's MetricsLogger.

Runs it alone in a pipecat test pipeline (via pipecat.tests.utils.run_test)
with a synthetic MetricsFrame -- no real STT/TTS service needed, so this
stays fast, unlike the Piper-backed end-to-end checks used during
development for the round_trip_to_reply/stt/tts stage_latency wiring.
"""
import io

import pytest
from loguru import logger
from pipecat.frames.frames import MetricsFrame
from pipecat.metrics.metrics import ProcessingMetricsData, TTFBMetricsData
from pipecat.pipeline.pipeline import Pipeline
from pipecat.tests.utils import run_test

from app.pipeline import MetricsLogger


@pytest.mark.asyncio
async def test_metrics_logger_logs_ttfb_and_passes_frame_through():
    pipeline = Pipeline([MetricsLogger(call_id="CA1", stage="tts")])
    metrics_frame = MetricsFrame(data=[TTFBMetricsData(processor="PiperTTSService#0", value=0.42)])

    log_buffer = io.StringIO()
    sink_id = logger.add(log_buffer, format="{message}")
    try:
        down, _up = await run_test(
            pipeline, frames_to_send=[metrics_frame], expected_down_frames=[MetricsFrame]
        )
    finally:
        logger.remove(sink_id)

    assert any(isinstance(f, MetricsFrame) for f in down)

    lines = [
        line
        for line in log_buffer.getvalue().splitlines()
        if "event=stage_latency" in line and "stage=tts" in line and "metric=ttfb" in line
    ]
    assert len(lines) == 1
    assert "call_id=CA1" in lines[0]
    assert "ms=420" in lines[0]


@pytest.mark.asyncio
async def test_metrics_logger_ignores_non_ttfb_metrics():
    pipeline = Pipeline([MetricsLogger(call_id="CA1", stage="stt")])
    metrics_frame = MetricsFrame(
        data=[ProcessingMetricsData(processor="DeepgramSTTService#0", value=0.1)]
    )

    log_buffer = io.StringIO()
    sink_id = logger.add(log_buffer, format="{message}")
    try:
        await run_test(pipeline, frames_to_send=[metrics_frame], expected_down_frames=[MetricsFrame])
    finally:
        logger.remove(sink_id)

    lines = [line for line in log_buffer.getvalue().splitlines() if "event=stage_latency" in line]
    assert lines == []
