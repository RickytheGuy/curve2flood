"""numba's compile cache, filled by several processes at once (curve2flood._compile_cache)."""
import errno
import multiprocessing
import os
import subprocess
import sys

import pytest
from numba.core.bytecode import FunctionIdentity
from numba.core.caching import IndexDataCacheFile

import curve2flood  # noqa: F401
from curve2flood import _compile_cache

ON_LINUX = pytest.mark.skipif(sys.platform != "linux", reason="what goes wrong without the guard was seen on Linux")
HOWS = [pytest.param("as it is", marks=ON_LINUX), "guarded", "guarded without fork"]
GUARD = """
import os
import sys
from numba import njit
if sys.argv[2] == "guarded without fork" and hasattr(os, "register_at_fork"):
    del os.register_at_fork  # as on Windows
if sys.argv[2] != "as it is":  # the guard alone: the package takes long to import
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location("_compile_cache", sys.argv[3])
    guard = module_from_spec(spec)
    spec.loader.exec_module(guard)
"""
SCALED = GUARD + """
def scaled(k):
    @njit
    def total(n):  # calls itself, so that it isn't inlined
        return k if n < 2 else total(n - 1) + total(n - 2) + k
    return total

by_one, by_ten = scaled(1.0), scaled(10.0)

@njit(cache=True)
def one(n):
    return by_one(n)

@njit(cache=True)
def ten(n):
    return by_ten(n)

for name in sys.argv[1].split(","):
    print(globals()[name](12))
"""

def run(script, cache, what, how):
    """What a script prints in a process of its own, a number a line."""
    done = subprocess.run([sys.executable, str(script), what, how, _compile_cache.__file__], capture_output=True,
                          text=True, env={**os.environ, "NUMBA_CACHE_DIR": str(cache)})
    return [float(line) for line in done.stdout.split()] if done.returncode == 0 else done.stderr[-1000:]


@pytest.mark.parametrize("how", HOWS)
def test_two_processes_code_doesn_t_mix_in_a_third(tmp_path, how):
    """Two processes each compile a function that calls one named the same as the other's, and a third loads both.
    The guard keeps them apart. Without it one is called for the other: this fails if a numba comes along that
    doesn't need the guard."""
    script, cache = tmp_path / "scaled.py", tmp_path / "cache"
    script.write_text(SCALED)
    (one,), (ten,) = run(script, cache, "one", how), run(script, cache, "ten", how)
    assert ten == pytest.approx(10 * one)
    assert (run(script, cache, "one,ten", how) == [one, ten]) == (how != "as it is")


def test_importing_curve2flood_guards_the_process():
    guard = IndexDataCacheFile.save
    assert guard.guards_the_cache  # this package's, or that of one imported before it
    assert _compile_cache.guard_compile_cache() and IndexDataCacheFile.save is guard


@pytest.mark.parametrize("owner, name", [(IndexDataCacheFile, "save"), (FunctionIdentity, "_unique_ids")])
def test_a_numba_that_keeps_its_cache_in_another_way_is_left_alone(monkeypatch, owner, name):
    monkeypatch.delattr(owner, name)
    assert not _compile_cache.guard_compile_cache()


def next_number(_):
    return next(FunctionIdentity._unique_ids)


@pytest.mark.parametrize("method", multiprocessing.get_all_start_methods())
def test_processes_count_from_places_of_their_own(method):
    """However they are started: afresh, as on Windows and macOS, or forked. A process counts from 1 without the guard."""
    with multiprocessing.get_context(method).Pool(1) as pool:
        numbers = next_number(None), pool.map(next_number, [None])[0]
    assert min(numbers) > 1_000_000 and abs(numbers[0] - numbers[1]) > 1_000_000


def test_two_processes_that_save_at_once_don_t_take_each_other_s_file(tmp_path, monkeypatch):
    """The second reads the index before the first has written to it. A third, with the index as the first left it,
    loads the first's code, not the second's."""
    first, second, third = (IndexDataCacheFile(str(tmp_path), "f-1.py3", (1.0, 2)) for _ in range(3))
    before = second._load_index()
    first.save("float64", "code for float64")
    after_first = third._load_index()
    monkeypatch.setattr(second, "_load_index", lambda: dict(before))
    second.save("float32", "code for float32")
    monkeypatch.setattr(third, "_load_index", lambda: after_first)
    assert third.load("float64") == "code for float64"

    fresh = IndexDataCacheFile(str(tmp_path), "f-1.py3", (1.0, 2))
    assert fresh.load("float32") == "code for float32"
    assert fresh.load("float64") is None  # its entry was lost: it's compiled again
    fresh.save("float64", "code for float64")
    assert fresh.load("float64") == "code for float64" and fresh.load("float32") == "code for float32"
    names = [path.name for path in tmp_path.glob("*.nbc")]
    assert len(names) == 2 and max(map(len, names)) <= len("f-1.py3..nbc") + 10  # Windows limits a path's length


def test_a_file_that_can_t_be_replaced_leaves_the_index_as_it_was(tmp_path, monkeypatch):
    """Windows doesn't let a file be replaced while another process reads it. numba passes over the error there."""
    cache = IndexDataCacheFile(str(tmp_path), "f-1.py3", (1.0, 2))
    cache.save("float64", "code for float64")

    def busy(*_):
        raise PermissionError(errno.EACCES, "being read")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", busy)
        with pytest.raises(PermissionError) as error:
            cache.save("float32", "code for float32")
    assert error.value.errno == errno.EACCES
    assert cache.load("float64") == "code for float64" and cache.load("float32") is None
    assert not list(tmp_path.glob("*.tmp.*"))
