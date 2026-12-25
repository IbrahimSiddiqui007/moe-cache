"""The first lines of a test's fake process that kills itself with SIGSEGV or SIGABRT: the kernel writes no core dump for it.

Why: a self-kill with a core-dump signal goes through the machine's core handler (kernel.core_pattern). On a CI runner that pipes it to a
helper (apport), the dying process is only reaped once the helper has read the core, which took over 10 s once (quick 51834275696: a fake
server's wait timed out). On the laptop every quick suite stored dozens of python cores with systemd-coredump. A process marked not dumpable
(prctl PR_SET_DUMPABLE 0) is skipped by the kernel before any helper starts; the core size limit 0 covers a core_pattern that writes a file.
The prctl line is the one that matters for a piping handler: a core limit of 0 alone still runs the helper (laptop, systemd-coredump: about
70 ms with nothing, 50 ms with the limit only, 10 ms with the prctl). Where prctl exists but is refused (a seccomp sandbox), the fake writes
one 'no_core_dump:' line to stderr, so a slow death there can be told apart.
The exit code is unchanged (-11 / -6). Where neither call exists (Windows, macOS) the lines do nothing.

Use: put PRELUDE at the start of the fake's source text."""

PRELUDE = ("try:\n"
           "    import resource as _nc_rs\n"
           "    _nc_rs.setrlimit(_nc_rs.RLIMIT_CORE, (0, 0))\n"
           "except Exception:\n"
           "    pass\n"
           "try:\n"
           "    import ctypes as _nc_ct, sys as _nc_sys\n"
           "    if _nc_sys.platform.startswith('linux'):\n"
           "        _nc_ct.CDLL(None).prctl(4, 0, 0, 0, 0)      # PR_SET_DUMPABLE = 4: not dumpable, so no core dump\n"
           "        if _nc_ct.CDLL(None).prctl(3, 0, 0, 0, 0) != 0:      # PR_GET_DUMPABLE: refused (a sandbox)\n"
           "            _nc_sys.stderr.write('no_core_dump: prctl(PR_SET_DUMPABLE, 0) was refused: this fake may wait on the core handler\\n')\n"
           "except Exception:\n"
           "    pass\n")
