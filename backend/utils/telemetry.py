"""
telemetry.py — Automated Performance & Resource Telemetry Logger
================================================================
Chapter 3 (Section 3.6.1: Technical Performance Data Collection) Implementation:
Records per-request inference metrics (timestamp, endpoint, modality, model ID,
verdict, fake probability, end-to-end latency in milliseconds, normalized CPU
utilization, and process RAM footprint) into `backend/logs/system_logs.csv` for
quantitative statistical evaluation in Chapter 4.
"""

# ==============================================================================
# 1. STANDARD LIBRARY & SYSTEM MONITORING IMPORTS
# ==============================================================================
import csv
import os
from datetime import datetime, timezone

import psutil

from config import LOG_FILE

# ==============================================================================
# 2. CSV SCHEMA & PROCESS HANDLE INITIALIZATION
# ==============================================================================
# Column headers matching the quantitative variables defined in Chapter 3
HEADERS = [
    "timestamp_utc",
    "endpoint",
    "media_type",
    "model_used",
    "verdict",
    "fake_probability",
    "latency_ms",
    "cpu_percent",
    "ram_used_mb",
]

# Bind a persistent handle to the active Flask worker process at module load
# time. Calling `cpu_percent(interval=None)` once on startup establishes an
# initial CPU tick baseline so subsequent calls return accurate measurements
# rather than 0.0.
_PROCESS = psutil.Process(os.getpid())
_PROCESS.cpu_percent(interval=None)


# ==============================================================================
# 3. TELEMETRY LOGGING ROUTINE
# ==============================================================================
def log_inference(
    endpoint: str,
    media_type: str,
    model_used: str,
    verdict: str,
    fake_prob: float,
    latency_ms: float,
) -> None:
    """
    Appends a single inference telemetry record to `logs/system_logs.csv`.

    Args:
        endpoint (str): Flask route invoked (e.g., '/api/detect/image').
        media_type (str): Modality analyzed ('image', 'video', or 'audio').
        model_used (str): Identifier of the Hugging Face model / fusion pipeline.
        verdict (str): Binary classification output ('REAL' or 'FAKE').
        fake_prob (float): Calibrated probability of synthetic manipulation [0, 1].
        latency_ms (float): End-to-end request processing time in milliseconds.
    """
    file_exists = os.path.isfile(LOG_FILE)

    # Measure Resident Set Size (RSS) physical memory consumed by the Flask
    # process and convert from bytes to megabytes (MB).
    ram_mb = round(_PROCESS.memory_info().rss / (1024 * 1024), 2)

    # Sample process CPU usage over a brief 100 ms window and divide by the
    # number of logical CPU cores so the reported percentage stays within 0–100%.
    logical_cores = psutil.cpu_count(logical=True) or 1
    cpu_pct = round(_PROCESS.cpu_percent(interval=0.1) / logical_cores, 2)

    # Write header row if creating the CSV for the first time, then append record
    with open(LOG_FILE, mode="a", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        if not file_exists:
            writer.writerow(HEADERS)

        writer.writerow([
            datetime.now(timezone.utc).isoformat(),
            endpoint,
            media_type,
            model_used,
            verdict,
            round(fake_prob, 4),
            round(latency_ms, 2),
            cpu_pct,
            ram_mb,
        ])