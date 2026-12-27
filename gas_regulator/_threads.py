"""Opt-in thread limiting for shared nodes; must run before JAX is imported."""
import os


def limit_threads_from_env():
    """If JAX_REGULATOR_MAX_CORES is set, pin the process to that many cores and make
    BLAS and XLA single-threaded (XLA otherwise sizes its pool to all cores, which can
    exceed a per-user thread limit). Does nothing when the variable is unset."""
    cap = os.environ.get("JAX_REGULATOR_MAX_CORES")
    if not cap:
        return
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
    try:
        n = int(cap)
    except ValueError:
        raise ValueError(f"JAX_REGULATOR_MAX_CORES must be an integer, got {cap!r}") from None
    try:
        avail = sorted(os.sched_getaffinity(0))
        if len(avail) > n:
            os.sched_setaffinity(0, set(avail[:n]))
    except (AttributeError, OSError):
        pass
