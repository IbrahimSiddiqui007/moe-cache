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


def listen(on_stop, pid=None):
    """Windows: create the event for this process and call on_stop() once, on a daemon thread, when it is set. Returns True when listening;
    False elsewhere or when the event cannot be made (the stop then stays TerminateProcess, as before)."""
    if not WINDOWS:
        return False
    try:
        k = _k32()
        h = k.CreateEventW(None, False, False, event_name(pid or os.getpid()))
        if not h:
            return False
    except Exception:
        return False

    def wait():
        if k.WaitForSingleObject(h, 0xFFFFFFFF) == 0:
            on_stop()
    threading.Thread(target=wait, daemon=True).start()
    return True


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
