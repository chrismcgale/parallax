"""Stereo visual odometry."""

import os

# Numba reads this at import. Four threads are sufficient here.
os.environ.setdefault("NUMBA_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
