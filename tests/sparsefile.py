"""Sparse test files on every system (CI-disk fix, 2026-12-03). Tests build big fake GGUFs (a real header, no tensor data) by extending a file with
truncate(). Linux and macOS leave the extended range as a hole; Windows NTFS allocates it unless the file is marked sparse first, so 10-30 GB fake
models filled the disk of the hosted Windows CI runner. truncate(f, size) / truncate_path(path, size) mark the file sparse on Windows (FSCTL_SET_SPARSE)
and then extend it; elsewhere they are plain truncate calls."""
import os, sys

FSCTL_SET_SPARSE = 0x900C4


def _set_sparse(fileno):
    if sys.platform != "win32":
        return
    import ctypes, msvcrt
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.DeviceIoControl.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                                    ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
    k32.DeviceIoControl.restype = wintypes.BOOL
    ret = wintypes.DWORD(0)
    if not k32.DeviceIoControl(wintypes.HANDLE(msvcrt.get_osfhandle(fileno)), FSCTL_SET_SPARSE, None, 0, None, 0, ctypes.byref(ret), None):
        raise OSError(ctypes.get_last_error(), "FSCTL_SET_SPARSE failed")


def _set_end(fileno, size):
    """Windows: the end of the file moved to size with SetFileInformationByHandle(FileEndOfFileInfo). Python's truncate() goes through the C runtime's
    _chsize_s, which writes zeros to grow a file, and written zeros take disk space even in a sparse file (the 10^4-case planner fuzz, about 100 fake
    models of up to 77 GB, filled the hosted runner's disk that way)."""
    import ctypes, msvcrt
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.SetFileInformationByHandle.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.SetFileInformationByHandle.restype = wintypes.BOOL
    end = ctypes.c_longlong(size)
    if not k32.SetFileInformationByHandle(wintypes.HANDLE(msvcrt.get_osfhandle(fileno)), 6, ctypes.byref(end), ctypes.sizeof(end)):   # 6 = FileEndOfFileInfo
        raise OSError(ctypes.get_last_error(), "SetFileInformationByHandle(FileEndOfFileInfo) failed")


def truncate(f, size):
    """f: a file opened for writing. Marks it sparse (Windows), flushes what was written, and extends (or cuts) it to size bytes."""
    f.flush()
    _set_sparse(f.fileno())
    if sys.platform == "win32":
        _set_end(f.fileno(), size)
    else:
        f.truncate(size)


def truncate_path(path, size):
    with open(path, "r+b") as f:
        truncate(f, size)
