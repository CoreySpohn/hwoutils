"""Process-wide JAX compile counter and timer built on ``jax.monitoring``.

Events used (names read from jax/_src/dispatch.py and jax/_src/compiler.py):

* ``/jax/core/compile/backend_compile_duration`` is a duration event wrapped
  around ``compile_or_get_cached``, so it fires for a real XLA compile and
  also for a persistent-cache load.
* ``/jax/compilation_cache/cache_hits`` is a plain event recorded inside that
  wrapped block, on the same thread and before the duration event, only when
  the program was loaded from the persistent cache.

JAX records no event that only a real backend compile (or only a cache load)
emits: with the persistent cache off nothing is recorded inside the compile
path, and ``/jax/compilation_cache/cache_misses`` exists only when the cache is
on (compilation_cache.py, ``put_executable_and_time``). So the two cases are
told apart by order: each cache-hit event adds one to a per-thread pending
counter (compiler.py, ``compile_or_get_cached``, after ``_cache_read``
succeeds) and the duration event that closes the same block consumes one. A
duration event with no pending hit is a real compile and adds one to the count
and its duration to the seconds.

``reset_pending`` clears only the calling thread's counter, at each test start
on the pytest thread, where no compile can be in flight. Other threads are left
alone because a background cache load may span a test boundary and must still
pair with its duration.

Two further totals are kept for the execution-time gate and the size report.
``backend_seconds`` adds every ``backend_compile_duration`` event, real compile
or cache load alike, so a test's execution time can exclude backend work that a
warm cache would skip. Trace and lowering time are deliberately not subtracted:
no cache removes them. ``lowered_bytes`` adds the bytecode size of every module
handed to ``compile_or_get_cached``, which JAX calls for a real compile and a
cache load alike, so the size does not depend on cache state. It is measured by
wrapping that function (JAX records no size event); if a future JAX moves it,
the size reads zero and the rest keeps working.

One assumption remains: other monitoring listeners neither raise nor compile
inside a compile. JAX calls listeners synchronously, so a raising listener
makes the compiling call itself raise and the test errors visibly; it can also
strand a pending hit on a thread other than the pytest thread, which is not
cleaned up.
"""

import hashlib
import io
import threading

import jax.monitoring

_BACKEND_COMPILE = "/jax/core/compile/backend_compile_duration"
_CACHE_HIT = "/jax/compilation_cache/cache_hits"

_count = 0
_seconds = 0.0
_cache_hits = 0
_backend_seconds = 0.0
_lowered_bytes = 0
_fingerprints: list[str] = []
_installed = False
_state = threading.local()


def _pending() -> int:
    return getattr(_state, "pending_hits", 0)


def _on_duration(event: str, duration: float, **kwargs) -> None:
    global _count, _seconds, _cache_hits, _backend_seconds
    if event != _BACKEND_COMPILE:
        return
    _backend_seconds += float(duration)
    pending = _pending()
    if pending > 0:
        _state.pending_hits = pending - 1
        _cache_hits += 1
        return
    _count += 1
    _seconds += float(duration)


def _on_event(event: str, **kwargs) -> None:
    if event == _CACHE_HIT:
        _state.pending_hits = _pending() + 1


def reset_pending() -> None:
    """Forget unpaired cache-hit events on the calling thread."""
    _state.pending_hits = 0


def _module_bytes(module) -> tuple[int, str]:
    """Return the serialized size and a fingerprint of an MLIR module.

    The fingerprint is a short hash of the module bytecode, so two requests for
    the same program share it in any process. A module that cannot be read
    gives ``(0, "")``; a probe must never fail a compile.
    """
    try:
        buffer = io.BytesIO()
        module.operation.write_bytecode(buffer)
        text = module.operation.get_asm(enable_debug_info=False, use_local_scope=True)
        return buffer.tell(), hashlib.blake2b(text.encode(), digest_size=8).hexdigest()
    except Exception:
        return 0, ""


def _wrap_compile_or_get_cached() -> None:
    """Record the lowered module size at every compile request."""
    try:
        from jax._src import compiler
    except ImportError:
        return
    original = getattr(compiler, "compile_or_get_cached", None)
    if original is None:
        return

    def compile_or_get_cached(backend, computation, *args, **kwargs):
        global _lowered_bytes
        size, fingerprint = _module_bytes(computation)
        _lowered_bytes += size
        if fingerprint:
            _fingerprints.append(fingerprint)
        return original(backend, computation, *args, **kwargs)

    compiler.compile_or_get_cached = compile_or_get_cached


def install() -> None:
    """Register the listeners once per process."""
    global _installed
    if _installed:
        return
    _wrap_compile_or_get_cached()
    jax.monitoring.register_event_duration_secs_listener(_on_duration)
    jax.monitoring.register_event_listener(_on_event)
    _installed = True


def compile_count() -> int:
    """Return the number of XLA programs compiled, excluding cache loads.

    Returns:
        Count of real XLA compiles since the listeners were installed.
    """
    return _count


def compile_seconds() -> float:
    """Return the backend compile time in seconds, excluding cache loads.

    Returns:
        Total backend compile time [s] since the listeners were installed.
    """
    return _seconds


def cache_hit_count() -> int:
    """Return the number of programs loaded from the persistent cache.

    A load is counted when its duration event closes it, the same moment a real
    compile is counted, so both fall in the same test and module.

    Returns:
        Count of programs loaded from the persistent cache.
    """
    return _cache_hits


def backend_seconds() -> float:
    """Return the backend compile time in seconds, cache loads included.

    Returns:
        Total ``backend_compile_duration`` [s] over real compiles and cache loads.
    """
    return _backend_seconds


def lowered_bytes() -> int:
    """Return the total bytecode size of the modules sent to the backend.

    Returns:
        Summed serialized size [bytes] of every lowered module, compiled or loaded.
    """
    return _lowered_bytes


def fingerprint_log() -> list[str]:
    """Return the fingerprint of every compile request, in order.

    Returns:
        One fingerprint per module sent to the backend, compiled or loaded.
        The same program requested twice appears twice.
    """
    return _fingerprints
