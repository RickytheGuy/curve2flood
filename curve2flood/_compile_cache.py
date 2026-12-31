"""
numba's compile cache, made safe for processes that fill it at the same time.

Curve2Flood processes started together on an empty cache each compile some of the functions and load the others' from
the cache. Two things in how numba (0.68) keeps them then go wrong, without a word or with a crash:

- Names. numba names the code it compiles for a function after the function, its argument types and a counter, and code
  is linked by name. The counter starts at 1 in every process, and a cached file also holds the functions its own calls.
  So a process that loads files from several others can be given two versions of a function under one name, and has code
  that was compiled along with one of them call the other.
- Files. The cached files of a function are numbered from 1, one for each set of argument types, with an index that says
  which types each holds. A process takes the first number that is free in the index as it reads it, without a lock. Two
  that do so at once for different types take the same number, and the later file replaces the earlier: a process with the
  earlier's index loads code compiled for other types than its own.

guard_compile_cache has each process count from a random place of its own, so that no two give a name to different code,
and has each file numbered by a digest of what it holds, and written before the index names it, so that two processes
only write the same file with the same function. Processes can still lose each other's index entries, which only has a
later one compile the function again. It changes how numba names what it compiles, for every library in the process, and
nothing of what it computes.

It works the same on Linux, macOS and Windows, whether processes are forked or started afresh, and takes no lock. Windows
doesn't let a file be replaced while another process reads it, and limits how long a path is: numba passes over the
first, which here leaves the index as it was, and the files' numbers are kept short for the second.

Importing this module guards the process. ARC, Curve2Flood and nencarta each have it, as any may be the only one in a
process: the first one imported guards it.
"""
import hashlib
import itertools
import os

_FILE_METHODS = ("save", "_load_index", "_save_index", "_data_name", "_save_data")


def guard_compile_cache() -> bool:
    """Guard the compile cache from here on in this process and those forked from it, and say whether it could: not with
    a numba that doesn't keep its cache as these notes have it."""
    try:
        from numba.core.bytecode import FunctionIdentity
        from numba.core.caching import IndexDataCacheFile
    except ImportError:
        return False

    if not hasattr(FunctionIdentity, "_unique_ids") or not all(hasattr(IndexDataCacheFile, name) for name in _FILE_METHODS):
        return False
    if getattr(IndexDataCacheFile.save, "guards_the_cache", False):  # already, by this module or another package's
        return True

    IndexDataCacheFile.save = _save
    _count_from_a_random_place()
    if hasattr(os, "register_at_fork"):  # a forked process has its parent's counter (Windows has no fork)
        os.register_at_fork(after_in_child=_count_from_a_random_place)
    return True


def _count_from_a_random_place() -> None:
    from numba.core.bytecode import FunctionIdentity

    FunctionIdentity._unique_ids = itertools.count(int.from_bytes(os.urandom(6), "big"))


def _save(self, key, data):
    """numba's IndexDataCacheFile.save, with the file numbered by its key and written before the index names it. A file
    that can't be written raises, as numba's does, with the index as it was."""
    name = self._data_name(int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:4], "big"))  # 10 digits at most
    self._save_data(name, data)
    overloads = self._load_index()
    if overloads.get(key) != name:
        overloads[key] = name
        self._save_index(overloads)


_save.guards_the_cache = True
guard_compile_cache()
