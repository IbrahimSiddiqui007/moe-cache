"""moe_cache_stopevent: a graceful stop of a launcher on Windows (LAUNCHER-1765).

Windows has no SIGTERM: the GUI and the on-demand listener ended the launcher with TerminateProcess, so its own exit work never ran (the plan
file stayed, no exit line). The launcher now waits on the named event Local\\moe-cache-stop-<launcher pid>; setting it runs the launcher's
normal stop (profile save request, llama-server stopped, atexit, exit line). request_stop() sets it and waits; the caller terminates as before
when it returns False. On other systems both are no-ops (SIGTERM is the graceful stop there).
"""
import os
import sys
import threading
import time

WINDOWS = os.name == "nt"


def event_name(pid):
    return f"Local\\moe-cache-stop-{int(pid)}"


def _k32():
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)          # own instance: the types set here do not touch ctypes.windll.kernel32
    k.CreateEventW.restype, k.CreateEventW.argtypes = wintypes.HANDLE, [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
    k.OpenEventW.restype, k.OpenEventW.argtypes = wintypes.HANDLE, [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    k.SetEvent.restype, k.SetEvent.argtypes = wintypes.BOOL, [wintypes.HANDLE]
    k.WaitForSingleObject.restype, k.WaitForSingleObject.argtypes = wintypes.DWORD, [wintypes.HANDLE, wintypes.DWORD]
    k.CloseHandle.restype, k.CloseHandle.argtypes = wintypes.BOOL, [wintypes.HANDLE]
    return k


_LOCK = threading.Lock()
_SLOT = {"handler": None, "pending": False, "waiting": False}     # one waiter per process; each run of the server swaps its own handler in


def _deliver():
    """The event was set: hand it to the run that holds the slot now; between runs (a retry, a re-plan) keep it pending for the next one."""
    with _LOCK:
        h = _SLOT["handler"]
        if h is None:
            _SLOT["pending"] = True
            return
    h()


def listen(on_stop, pid=None):
    """Windows: make sure the event for this process exists and one waiter thread watches it, and make on_stop the handler of the current run
    (critic compact-1 F2 on ac873b82: a launcher runs llama-server more than once (OOM re-plan, KV retry, probes); one waiter per run let a stale
    run's handler take the stop). A stop that came between runs is handed to this one at once. Returns True when listening; False elsewhere or
    when the event cannot be made (the stop then stays TerminateProcess, as before)."""
    if not WINDOWS:
        return False
    with _LOCK:
        _SLOT["handler"] = on_stop
        pending, _SLOT["pending"] = _SLOT["pending"], False
        start = not _SLOT["waiting"]
    if start:
        try:
            k = _k32()
            h = k.CreateEventW(None, False, False, event_name(pid or os.getpid()))
            if not h:
                return False
        except Exception:
            return False

        def wait():
            while k.WaitForSingleObject(h, 0xFFFFFFFF) == 0:
                _deliver()
        with _LOCK:
            _SLOT["waiting"] = True
        threading.Thread(target=wait, daemon=True).start()
    if pending:
        threading.Thread(target=on_stop, daemon=True).start()
    return True


def release(on_stop):
    """The run that installed on_stop has ended: a stop from now until the next run is kept pending (no effect when another run took the slot)."""
    with _LOCK:
        if _SLOT["handler"] is on_stop:
            _SLOT["handler"] = None


def request_stop(pid, timeout=45.0, proc=None):
    """Set the stop event of launcher `pid` and wait up to `timeout` s for `proc` (its Popen) to end. True = it ended (the graceful stop
    worked); False = no such event (an older launcher, or not Windows), or still running: the caller terminates it as before."""
    if not WINDOWS:
        return False
    try:
        k = _k32()
        h = k.OpenEventW(0x0002, False, event_name(pid))      # EVENT_MODIFY_STATE
        if not h:
            return False
        k.SetEvent(h)
        k.CloseHandle(h)
    except Exception:
        return False
    if proc is None:
        return True
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if proc.poll() is not None:
            return True
        time.sleep(0.25)
    return False


if __name__ == "__main__":          # tools: python moe_cache_stopevent.py PID  (sets the event; exit 0 when it existed)
    sys.exit(0 if len(sys.argv) == 2 and request_stop(int(sys.argv[1])) else 1)
