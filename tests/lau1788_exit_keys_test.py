#!/usr/bin/env python3
"""LAUNCHER-1788: once the server has exited, the first stop key is only counted (the exit work runs whole), a second one raises (a stuck exit can still be
forced), and the next spawn takes the default handler back (a key counted since the last exit stops that spawn). Real SIGINTs to this test's own process
(POSIX only; on Windows the same handler is set for Ctrl+Break through _sig_int, LAUNCHER-1787)."""
import os, signal, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin")); sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import moe_cache as mc  # noqa: E402
import launcher_src  # noqa: E402
FAILS = []
def check(c, w):
    print(("ok   " if c else "FAIL ") + w)
    if not c: FAILS.append(w)
def key():
    os.kill(os.getpid(), signal.SIGINT)
    time.sleep(0.05)                    # the handler runs at the next bytecode in the main thread
signal.signal(signal.SIGINT, signal.default_int_handler)
if os.name != "nt":
    mc.exit_keys_on()
    check(signal.getsignal(signal.SIGINT) is mc.EXIT_KEYS, "after the server exits the exit-key handler is set")
    try:
        key(); raised = False
    except KeyboardInterrupt:
        raised = True
    check(not raised and mc.EXIT_KEYS.n == 1, "the first stop key after the exit is only counted: it cannot cut the exit work")
    try:
        key(); raised = False
    except KeyboardInterrupt:
        raised = True
    check(raised, "a second stop key raises: a launcher stuck in its exit work can still be forced out")
    mc.exit_keys_on()                   # handler still EXIT_KEYS: not reset over itself (only over the default handler)
    check(mc.EXIT_KEYS.n == 2, "exit_keys_on does not reset a count it did not start from the default handler")
    try:
        mc.exit_keys_off(); raised = False
    except KeyboardInterrupt:
        raised = True
    check(raised and signal.getsignal(signal.SIGINT) is signal.default_int_handler, "a spawn after counted keys gets the default handler back and is stopped")
    mc.exit_keys_on()
    try:
        mc.exit_keys_off(); raised = False
    except KeyboardInterrupt:
        raised = True
    check(not raised and signal.getsignal(signal.SIGINT) is signal.default_int_handler, "a spawn with no key since the exit just gets the default handler back")
    try:
        key(); raised = False
    except KeyboardInterrupt:
        raised = True
    check(raised, "back on the default handler, the first Ctrl-C raises again (a retry's server stays stoppable)")
    h = lambda n, f: None
    signal.signal(signal.SIGINT, h); mc.exit_keys_on()
    check(signal.getsignal(signal.SIGINT) is h, "a handler that is not the default one (a service wrapper's, say) is left alone")
    signal.signal(signal.SIGINT, signal.default_int_handler)
if os.name != "nt":                   # critic 29da7553 F1: guard_child's finally put the default handler back over EXIT_KEYS when run_child_once returned
    signal.signal(signal.SIGINT, signal.default_int_handler)
    @mc.guard_child
    def _ends_after_stop():
        mc.exit_keys_on()
        return 0
    _ends_after_stop()
    check(signal.getsignal(signal.SIGINT) is mc.EXIT_KEYS, "guard_child keeps EXIT_KEYS when the run it wraps set it (no gap before run_child sets it again)")
    @mc.guard_child
    def _fails_after_stop():
        mc.exit_keys_on()
        raise RuntimeError("x")
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        _fails_after_stop()
    except RuntimeError:
        pass
    check(signal.getsignal(signal.SIGINT) is mc.EXIT_KEYS, "the same on guard_child's error path")
    signal.signal(signal.SIGINT, signal.default_int_handler)
src = launcher_src.read_launcher_src()
check("exit_keys_off()" in src[src.index("def guard_child"):src.index("def guard_child") + 600], "guard_child takes the default handler back before every spawn")
i = src.index("def run_child(")
check("exit_keys_on()" in src[i:i + 1500], "run_child sets the exit-key handler when the last server has exited")
i = src.index('seen["user_stop"] = bool(first_int[1])')
check("exit_keys_on()" in src[i - 400:i], "run_child_once sets it after a stop was asked (no retry follows)")
print("FAIL lau1788_exit_keys_test" if FAILS else "PASS lau1788_exit_keys_test"); sys.exit(1 if FAILS else 0)
