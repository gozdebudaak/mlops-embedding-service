"""The inference service.

Importing this package limits the thread pools of the numeric libraries,
and it has to happen here: before numpy, scipy, scikit-learn and torch are
imported by the modules of the package.
"""

from __future__ import annotations

import os

INFERENCE_THREADS_ENV = "INFERENCE_THREADS"


def limit_library_threads() -> None:
    """Pass INFERENCE_THREADS (default 1) on to the numeric libraries.

    Each of them creates thread pools (OpenMP, OpenBLAS) when it is loaded and
    sizes them from the cores of the machine, which in a container is the
    whole node and not the CPU limit. OMP_NUM_THREADS is the setting all of
    them read, and only at load time: once a library is loaded, its OpenMP
    limit can be changed for the calling thread only, and requests run in
    other threads.
    """
    os.environ.setdefault("OMP_NUM_THREADS", os.environ.get(INFERENCE_THREADS_ENV, "1"))


limit_library_threads()
