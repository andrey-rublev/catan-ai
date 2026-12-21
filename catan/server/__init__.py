"""Tidehold game server."""

import os

# Small inference batches run concurrently with live play.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

from .app import app

__all__ = ["app"]
