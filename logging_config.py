"""
Logging configuration for Nexus.

Two modes selected by LOG_FORMAT in .env (or environment):
  - "json"  (default in production / Docker) — one JSON object per line,
             easy to ingest into Datadog, CloudWatch, Loki, etc.
  - "text"  (default locally) — human-readable coloured output.

Usage — call once at startup before any loggers are used:
    from logging_config import setup_logging
    setup_logging()
"""

import json
import logging
import sys
import time
from typing import Any


# ── JSON formatter ────────────────────────────────────────────────────────────

class JsonFormatter(logging.Formatter):
    """
    Emits one JSON object per log record.

    Every line contains:
        ts        ISO-8601 timestamp
        level     DEBUG / INFO / WARNING / ERROR / CRITICAL
        logger    dotted logger name  (e.g. "agent.graph")
        msg       formatted message string
        + any extra fields passed via logger.info("…", extra={…})
    """

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts":     self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level":  record.levelname,
            "logger": record.name,
            "msg":    record.getMessage(),
        }

        # Attach exception info when present
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)

        # Attach any extra fields the caller passed in
        skip = {
            "args", "created", "exc_info", "exc_text", "filename",
            "funcName", "levelname", "levelno", "lineno", "message",
            "module", "msecs", "msg", "name", "pathname", "process",
            "processName", "relativeCreated", "stack_info", "taskName",
            "thread", "threadName",
        }
        for key, val in record.__dict__.items():
            if key not in skip:
                payload[key] = val

        return json.dumps(payload, default=str)


# ── Text formatter ────────────────────────────────────────────────────────────

_TEXT_FMT  = "%(asctime)s  %(levelname)-8s  %(name)-30s  %(message)s"
_DATE_FMT  = "%H:%M:%S"


# ── Setup ─────────────────────────────────────────────────────────────────────

def setup_logging(log_format: str = "text", log_level: str = "INFO") -> None:
    """
    Configure the root logger.

    Args:
        log_format: "json" or "text"
        log_level:  standard Python level name ("DEBUG", "INFO", etc.)
    """
    level = getattr(logging, log_level.upper(), logging.INFO)

    if log_format == "json":
        formatter = JsonFormatter()
    else:
        formatter = logging.Formatter(_TEXT_FMT, datefmt=_DATE_FMT)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(level)
    # Remove any handlers that uvicorn / gunicorn may have already attached
    root.handlers.clear()
    root.addHandler(handler)

    # Quieten noisy third-party loggers
    for noisy in ("httpx", "httpcore", "urllib3", "sentence_transformers",
                  "transformers", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    logging.getLogger(__name__).info(
        "logging configured | format=%s | level=%s", log_format, log_level
    )
