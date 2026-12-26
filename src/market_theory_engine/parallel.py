"""Run independent pieces of one task on several cores. The pieces are fixed before the start and the results come back in the
order of the list, so the output does not depend on the number of cores."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache, wraps
from threading import Lock, RLock, local

import scipy.linalg  # noqa: F401  its math library must be loaded before the controller looks for libraries
from threadpoolctl import ThreadpoolController


@lru_cache(maxsize=1)
def _controller() -> ThreadpoolController:
    return ThreadpoolController()        # finding the libraries takes 15 ms, so it is done once


_lock, _open = Lock(), []


@contextmanager
def one_blas_thread():
    """Matrix products use one thread. With several threads they add in another order and the last digits change, so two
    computers would not agree. The first one in sets the limit and the last one out removes it; threads can nest it."""
    with _lock:
        if not _open:
            _open.append(_controller().limit(limits=1, user_api="blas"))
        _open.append(None)
    try:
        yield
    finally:
        with _lock:
            _open.pop()
            if len(_open) == 1:
                _open.pop().restore_original_limits()


_here = local()
_compiled = RLock()


@contextmanager
def cores(n: int):
    """How many cores ``run_all`` may use inside this block. It counts for the calling thread only, so the pieces themselves
    never start more threads."""
    old = getattr(_here, "n", 1)
    _here.n = max(1, int(n))
    try:
        yield
    finally:
        _here.n = old


def n_cores() -> int:
    return getattr(_here, "n", 1)


def one_at_a_time(f):
    """For compiled functions that use threads of their own: some systems stop the program when two of them run at once."""
    @wraps(f)
    def g(*a):
        with _compiled:
            return f(*a)
    return g


def run_all(jobs: list) -> list:
    """Results of functions without arguments. Threads, not processes: the long steps release the lock of Python, nothing is
    copied, and scripts on Windows need no main guard."""
    n = min(n_cores(), len(jobs))
    if n <= 1:
        return [f() for f in jobs]
    with ThreadPoolExecutor(n) as ex:
        return [q.result() for q in [ex.submit(f) for f in jobs]]
