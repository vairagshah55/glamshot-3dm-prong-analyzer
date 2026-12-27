"""Shared flushing logger so backend progress is visible immediately in uvicorn and child processes."""
from __future__ import annotations
import logging
import os
import sys

LOGGER_NAME = "prong-trimmer"


class _FlushingStreamHandler(logging.StreamHandler):
    def emit(self, record: logging.LogRecord) -> None:
        if getattr(self.stream, "closed", False):
            return
        try:
            super().emit(record)
            self.flush()
        except (ValueError, OSError):
            pass


def configure_logging() -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    level_name = os.environ.get("PRONG_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logger.setLevel(level)
    if not any(isinstance(h, _FlushingStreamHandler) for h in logger.handlers):
        h = _FlushingStreamHandler(sys.stdout)
        h.setLevel(level)
        h.setFormatter(logging.Formatter(
            "%(asctime)s.%(msecs)03d | %(levelname)-7s | %(processName)-12s | %(message)s",
            datefmt="%H:%M:%S",
        ))
        logger.addHandler(h)
    logger.propagate = False
    return logger


def get_logger() -> logging.Logger:
    return configure_logging()
