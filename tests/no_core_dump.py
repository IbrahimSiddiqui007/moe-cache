"""The first lines of a test's fake process that kills itself with SIGSEGV or SIGABRT: the kernel writes no core dump for it.

Why: a self-kill with a core-dump signal goes through the machine's core handler (kernel.core_pattern). On a CI runner that pipes it to a
helper (apport), the dying process is only reaped once the helper has read the core, which took over 10 s once (quick 51834275696: a fake
server's wait timed out). On the laptop every quick suite stored dozens of python cores with systemd-coredump. A process marked not dumpable
(prctl PR_SET_DUMPABLE 0) is skipped by the kernel before any helper starts; the core size limit 0 covers a core_pattern that writes a file.
The exit code is unchanged (-11 / -6). Where neither call exists (Windows, macOS) the lines do nothing.

Use: put PRELUDE at the start of the fake's source text."""

PRELUDE = ("try:\n"
           "    import ctypes as _nc_ct, resource as _nc_rs\n"
           "    _nc_rs.setrlimit(_nc_rs.RLIMIT_CORE, (0, 0))\n"
           "    _nc_ct.CDLL(None).prctl(4, 0, 0, 0, 0)      # PR_SET_DUMPABLE = 4: not dumpable, so no core dump\n"
           "except Exception:\n"
           "    pass\n")
