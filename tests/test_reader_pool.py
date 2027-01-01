"""Tests for parallel reads through the BioFile reader pool (`max_readers`)."""

from __future__ import annotations

import asyncio
import gc
import logging
import math
import pickle
import random
import sys
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock, patch

import numpy as np
import psutil
import pytest

from bffile import BioFile, _biofile, _lazy_array, _reader_factory, _reader_pool
from bffile._lazy_array import _split_region
from bffile._reader_factory import ExtraReaderFactory
from bffile._reader_pool import ReaderPool, run_parallel

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

SKIP_FD = pytest.mark.skipif(sys.platform == "win32", reason="counts POSIX fds")


def _num_fds() -> int:
    return psutil.Process().num_fds()


def _count_calls(bf: BioFile) -> list[int]:
    """Count calls to `bf._read_plane` (thread-safe)."""
    calls = [0]
    lock = threading.Lock()
    orig = bf._read_plane

    def spy(*args: Any) -> np.ndarray:
        with lock:
            calls[0] += 1
        return orig(*args)

    bf._read_plane = spy  # type: ignore[method-assign]
    return calls


def _force_overlap(bf: BioFile) -> None:
    """Make the first two `bf._read_plane` calls wait for each other.

    Both run inside a lease, so the pool must hand out a second reader.  Without
    this, small reads can all finish on the main reader before another thread
    finds it busy.
    """
    barrier = threading.Barrier(2, timeout=30)
    calls = [0]
    lock = threading.Lock()
    orig = bf._read_plane

    def spy(*args: Any) -> np.ndarray:
        with lock:
            calls[0] += 1
            wait = calls[0] <= 2
        if wait:
            barrier.wait()
        return orig(*args)

    bf._read_plane = spy  # type: ignore[method-assign]


def _region_jobs(bf: BioFile, rng: random.Random) -> list[tuple]:
    """Up to 4 planes and 2 sub-regions per series/resolution."""
    jobs = []
    for s in range(len(bf)):
        for r in range(bf.core_metadata(s).resolution_count):
            shape = bf.core_metadata(s, r).shape
            n_planes = shape.t * shape.c * shape.z
            for idx in rng.sample(range(n_planes), min(4, n_planes)):
                t, rest = divmod(idx, shape.c * shape.z)
                c, z = divmod(rest, shape.z)
                for _ in range(2):
                    h, w = min(shape.y, 300), min(shape.x, 300)
                    y0 = rng.randrange(shape.y - h + 1)
                    x0 = rng.randrange(shape.x - w + 1)
                    yx = (slice(y0, y0 + h), slice(x0, x0 + w))
                    jobs.append((s, r, t, c, z, *yx))
    return jobs


def test_max_readers_validation(simple_file: Path) -> None:
    with pytest.raises(ValueError, match="max_readers"):
        BioFile(simple_file, max_readers=0)


def test_parallel_reads_match_serial(
    any_file: Path, request: pytest.FixtureRequest
) -> None:
    """Shuffled reads from 8 threads on 4 readers match serial reads."""
    if any_file.name == "example.bmp":
        request.applymarker(
            pytest.mark.xfail(
                reason="Bio-Formats BMPReader sub-region reads depend on the "
                "previous read, even with a single reader"
            )
        )
    rng = random.Random(0)
    with BioFile(any_file, max_readers=1) as serial:
        jobs = _region_jobs(serial, rng)

        def read_serial(j: tuple) -> np.ndarray:
            s, r, t, c, z, ys, xs = j
            return serial.read_plane(t, c, z, ys, xs, series=s, resolution=r)

        expected = [read_serial(j).copy() for j in jobs]

    order = list(range(len(jobs))) * 2
    rng.shuffle(order)
    with BioFile(any_file, max_readers=4) as bf:

        def read(i: int) -> bool:
            s, r, t, c, z, ys, xs = jobs[i]
            got = bf.read_plane(t, c, z, ys, xs, series=s, resolution=r)
            return np.array_equal(got, expected[i])

        with ThreadPoolExecutor(8) as ex:
            assert all(ex.map(read, order))

        # whole (small) arrays: split across readers by plane
        for s in range(len(bf)):
            arr = bf.as_array(s)
            if arr.nbytes < 50e6:
                with BioFile(any_file, max_readers=1) as serial:
                    ref = np.asarray(serial.as_array(s))
                np.testing.assert_array_equal(np.asarray(arr), ref)


def test_parallel_reads_with_options(data_dir: Path) -> None:
    path = data_dir / "ND2_dims_p4z5t3c2y32x32.nd2"
    opts = {"nativend2.chunkmap": False}
    with BioFile(path, options=opts, max_readers=1) as serial:
        expected = [np.asarray(serial.as_array(s)) for s in range(len(serial))]
    with BioFile(path, max_readers=4, options=opts) as bf:
        _force_overlap(bf)
        with ThreadPoolExecutor(4) as ex:
            got = list(ex.map(lambda s: np.asarray(bf.as_array(s)), range(len(bf))))
        assert len(bf._pool.all) > 1  # type: ignore[union-attr]
        for g, e in zip(got, expected, strict=True):
            np.testing.assert_array_equal(g, e)


def test_split_within_plane_only_when_tiled(data_dir: Path) -> None:
    # SVS has 256x256 tiles: one big plane is split into tile-aligned regions
    with BioFile(data_dir / "CMU-1.svs", max_readers=1) as serial:
        expected = np.asarray(serial.as_array()[0, 0, 0, 1000:4000, 2000:5000])
    with BioFile(data_dir / "CMU-1.svs", max_readers=4) as bf:
        calls = _count_calls(bf)
        got = np.asarray(bf.as_array()[0, 0, 0, 1000:4000, 2000:5000])
        np.testing.assert_array_equal(got, expected)
        assert calls[0] == 16  # 4x4 tile-aligned regions

    # ND2 reports full-width tiles: one read per plane, never split
    with BioFile(data_dir / "compressed_lossless.nd2", max_readers=4) as bf:
        arr = bf.as_array()
        calls = _count_calls(bf)
        np.asarray(arr[(0,) * (arr.ndim - 2)])
        assert calls[0] == 1
        calls[0] = 0
        first_planes = arr[:, :, : min(2, arr.shape[2])]
        np.asarray(first_planes)
        assert calls[0] == np.prod(first_planes.shape[:3])


@pytest.mark.parametrize("max_readers", [1, 4])
def test_read_plane_threads_different_series(data_dir: Path, max_readers: int) -> None:
    """Regression: read_plane used the shared reader with no lock."""
    path = data_dir / "s_3_t_1_c_3_z_5.ome.tiff"
    with BioFile(path, max_readers=max_readers) as bf:
        expected = {s: bf.read_plane(z=2, series=s).copy() for s in range(3)}

        def hammer(s: int) -> int:
            wrong = 0
            for _ in range(150):
                wrong += not np.array_equal(bf.read_plane(z=2, series=s), expected[s])
            return wrong

        with ThreadPoolExecutor(3) as ex:
            assert sum(ex.map(hammer, range(3))) == 0


def test_overlapping_ensure_open(data_dir: Path) -> None:
    """Regression: overlapping ensure_open blocks closed the file under each other."""
    bf = BioFile(data_dir / "CMU-1-Small-Region.svs")
    bf.open()
    bf.close()

    def work(_: int) -> None:
        for _ in range(15):
            with bf.ensure_open():
                for _ in range(3):
                    bf.read_plane(y=slice(0, 64), x=slice(0, 64))

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(work, range(4)))
    assert bf.closed
    bf.destroy()


@SKIP_FD
@pytest.mark.parametrize(
    "name", ["s_3_t_1_c_3_z_5.ome.tiff", "DICOM_samples_MR-MONO2-8-16x-heart.dcm"]
)  # suspend path, and full-close (rebuild) path
def test_close_open_while_reading(data_dir: Path, name: str) -> None:
    path = data_dir / name
    with BioFile(path):  # warm up: load classes, jars, etc.
        pass
    fd0 = _num_fds()
    bf = BioFile(path, max_readers=4).open()
    n_series = min(3, len(bf))
    expected = {s: np.asarray(bf.as_array(s)) for s in range(n_series)}
    errors: list[BaseException] = []
    wrong = [0]
    stop = time.monotonic() + 1.5

    def hammer(s: int) -> None:
        while time.monotonic() < stop:
            try:
                if not np.array_equal(np.asarray(bf.as_array(s)), expected[s]):
                    wrong[0] += 1
            except RuntimeError as e:
                if "not open" not in str(e):
                    errors.append(e)
            except BaseException as e:
                errors.append(e)

    threads = [threading.Thread(target=hammer, args=(i % n_series,)) for i in range(6)]
    for t in threads:
        t.start()
    while time.monotonic() < stop:
        bf.close()
        time.sleep(0.005)
        bf.open()
    for t in threads:
        t.join()

    assert not errors, errors[:3]
    assert wrong[0] == 0
    bf.destroy()
    assert _num_fds() <= fd0


@SKIP_FD
def test_unreferenced_biofile_closes_all_readers(data_dir: Path) -> None:
    path = data_dir / "CMU-1.svs"
    with BioFile(path) as bf:
        np.asarray(bf.as_array(0, 1)[0, 0, 0, :2048, :2048])
    fd0 = _num_fds()

    def make() -> int:
        bf = BioFile(path, max_readers=6).open()
        np.asarray(bf.as_array(0, 1)[0, 0, 0, :2048, :2048])
        return len(bf._pool.all)  # type: ignore[union-attr]

    assert make() > 1
    gc.collect()
    assert _num_fds() <= fd0


class _FakeReader:
    """Stands in for a Java reader in pool-level tests."""

    def __init__(self, interrupt_reopen: bool = False) -> None:
        self.interrupt_reopen = interrupt_reopen

    def getCoreMetadataList(self) -> list:
        return []

    def close(self, file_only: bool = False) -> None:
        pass

    def reopenFile(self) -> None:
        if self.interrupt_reopen:
            raise KeyboardInterrupt


def _in_thread(fn: Callable[[], Any], timeout: float = 10) -> BaseException | None:
    """Run `fn` in a thread; return its exception, or raise if it doesn't finish."""
    errors: list[BaseException] = []

    def run() -> None:
        try:
            fn()
        except BaseException as e:
            errors.append(e)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout)
    assert not t.is_alive(), "timed out"
    return errors[0] if errors else None


def test_interrupted_reader_open_does_not_block_close() -> None:
    # e.g. Ctrl-C while an extra reader opens: closing afterwards must not hang
    def interrupted() -> Any:
        raise KeyboardInterrupt

    pool = ReaderPool(_FakeReader(), interrupted, max_readers=2)  # type: ignore
    with pool.lease():  # the main reader is busy, so the next lease creates one
        error = _in_thread(lambda: pool.release(pool.acquire()))
    assert isinstance(error, KeyboardInterrupt)
    assert _in_thread(pool.destroy) is None


def test_interrupted_reader_reopen_does_not_block_close() -> None:
    extra = _FakeReader(interrupt_reopen=True)
    pool = ReaderPool(_FakeReader(), lambda: extra, max_readers=2)  # type: ignore
    with pool.lease():
        assert _in_thread(lambda: pool.release(pool.acquire())) is None
    assert extra in pool.all
    pool.suspend()
    pool.reopen()  # reopens the main reader; extra readers reopen on next lease
    with pytest.raises(KeyboardInterrupt):
        with pool.lease():  # takes (and reopens) the extra reader first
            pass
    assert _in_thread(pool.destroy) is None


def test_failing_extra_reader_falls_back(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_: Any) -> Any:
        raise OSError("simulated failure")

    monkeypatch.setattr(ExtraReaderFactory, "_open", boom)
    path = data_dir / "s_3_t_1_c_3_z_5.ome.tiff"
    with BioFile(path, max_readers=1) as serial:
        expected = np.asarray(serial.as_array())
    with BioFile(path, max_readers=4) as bf:
        with pytest.warns(RuntimeWarning, match="could not create an extra reader"):
            with ThreadPoolExecutor(4) as ex:
                got = list(ex.map(lambda _: np.asarray(bf.as_array()), range(4)))
        assert len(bf._pool.all) == 1  # type: ignore[union-attr]
    for g in got:
        np.testing.assert_array_equal(g, expected)


def test_pickle_keeps_max_readers(simple_file: Path) -> None:
    with BioFile(simple_file, max_readers=3) as bf:
        restored = pickle.loads(pickle.dumps(bf))
        assert restored._max_readers == 3
        np.testing.assert_array_equal(
            np.asarray(restored.as_array()), np.asarray(bf.as_array())
        )
        restored.destroy()

        state = bf.__getstate__()
        del state["max_readers"]  # state pickled by older bffile versions
        old = BioFile.__new__(BioFile)
        old.__setstate__(state)
        assert old._max_readers == 1
        old.destroy()


@pytest.mark.parametrize("original_meta", [False, True])
def test_memoized_extra_readers(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, original_meta: bool
) -> None:
    monkeypatch.setattr(_biofile, "BIOFORMATS_MEMO_DIR", tmp_path)
    path = data_dir / "s_3_t_1_c_3_z_5.ome.tiff"
    with BioFile(path, memoize=1, original_meta=original_meta):  # writes the memo file
        pass

    def memo_files() -> list[tuple[str, int]]:
        return sorted((str(p), p.stat().st_mtime_ns) for p in tmp_path.rglob("*"))

    before = memo_files()
    assert before
    with BioFile(path, memoize=1, original_meta=original_meta, max_readers=4) as bf:
        _force_overlap(bf)
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(lambda s: np.asarray(bf.as_array(s)), [0, 1, 2, 0, 1, 2]))
        assert len(bf._pool.all) > 1  # type: ignore[union-attr]
    assert memo_files() == before


@contextmanager
def _extra_readers(path: Path, **kwargs: Any) -> Iterator[list[Any]]:
    """Create 3 extra readers of a file."""
    with BioFile(path, max_readers=4, **kwargs) as bf:
        readers = [bf._pool._factory() for _ in range(3)]  # type: ignore[union-attr]
        yield readers
        for reader in readers:
            reader.close()


@pytest.mark.parametrize("memoize", [0, 1])
def test_extra_readers_are_copies(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, memoize: int
) -> None:
    monkeypatch.setattr(_biofile, "BIOFORMATS_MEMO_DIR", tmp_path)
    parse = Mock(side_effect=AssertionError("parsed the file again"))
    with patch.object(ExtraReaderFactory, "_new_reader", parse):
        with _extra_readers(
            data_dir / "s_3_t_1_c_3_z_5.ome.tiff", memoize=memoize
        ) as readers:
            for reader in readers:
                # the OME metadata isn't copied, as it can take a lot of memory
                assert reader.getMetadataStore().getImageCount() == 0


@pytest.mark.parametrize("step", ["_serialize", "_deserialize"])
def test_extra_readers_that_cannot_be_copied(
    data_dir: Path, caplog: pytest.LogCaptureFixture, step: str
) -> None:
    caplog.set_level(logging.INFO, "bffile")
    fail = Mock(side_effect=OSError("simulated failure"))
    with patch.object(_reader_factory, step, fail):
        with _extra_readers(data_dir / "s_3_t_1_c_3_z_5.ome.tiff"):
            fail.assert_called_once()  # not tried again
    assert caplog.text.count("simulated failure") == 1


def test_interrupted_copy_closes_the_reader(data_dir: Path) -> None:
    reader = Mock()
    reader.reopenFile.side_effect = KeyboardInterrupt
    with patch.object(_reader_factory, "_deserialize", return_value=reader):
        with pytest.raises(KeyboardInterrupt):
            with _extra_readers(data_dir / "s_3_t_1_c_3_z_5.ome.tiff"):
                pass
    reader.close.assert_called_once()


def test_interrupted_open_closes_the_file(data_dir: Path) -> None:
    bf = BioFile(data_dir / "s_3_t_1_c_3_z_5.ome.tiff", max_readers=2)
    with patch.object(
        _reader_factory, "_serialize", side_effect=KeyboardInterrupt
    ) as copy:
        with pytest.raises(KeyboardInterrupt):
            bf.open()
    (main,) = copy.call_args.args
    assert main.getCurrentFile() is None
    assert bf.closed
    with bf:  # can be opened again
        assert bf._pool is not None


def test_extra_readers_are_created_one_at_a_time() -> None:
    creating = threading.Lock()

    def create() -> Any:
        assert creating.acquire(blocking=False), "created two readers at once"
        time.sleep(0.01)
        creating.release()
        return _FakeReader()

    pool = ReaderPool(_FakeReader(), create, max_readers=4)  # type: ignore
    barrier = threading.Barrier(4, timeout=30)

    def hold(_: int) -> None:
        with pool.lease():
            barrier.wait()

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(hold, range(4)))
    assert len(pool.all) == 4


def test_zarr_parallel_reads(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    zarr = pytest.importorskip("zarr")
    from bffile._zarr._array_store import BFArrayStore

    loop_threads: list[bool] = []
    orig: Callable = BFArrayStore._read_chunk

    def spy(self: Any, coords: Any) -> bytes:
        try:
            asyncio.get_running_loop()
            loop_threads.append(True)
        except RuntimeError:
            loop_threads.append(False)
        return orig(self, coords)

    monkeypatch.setattr(BFArrayStore, "_read_chunk", spy)
    with BioFile(data_dir / "CMU-1.svs", max_readers=4) as bf:
        expected = np.asarray(bf.as_array(0, 1)[0, 0, 0, :2048, :2048])
        _force_overlap(bf)
        store = bf.to_zarr_store(0, 1, tile_size=(512, 512))
        got = zarr.open_array(store, mode="r")[0, 0, 0, :2048, :2048]
        np.testing.assert_array_equal(got, expected)
        assert loop_threads and not any(loop_threads)  # never on the event loop
        assert len(bf._pool.all) > 1  # type: ignore[union-attr]


def test_split_region() -> None:
    # 256px tiles: chunks start at 512px and double until at most 32
    chunks = _split_region(0, 8228, 0, 11500, 256, 256, 11500, max_chunks=32)
    assert 2 < len(chunks) <= 32
    covered = np.zeros((8228, 11500), dtype=np.uint8)
    for y0, y1, x0, x1 in chunks:
        covered[y0:y1, x0:x1] += 1
    assert (covered == 1).all()  # every pixel read exactly once
    # a region already below the cap keeps 512px chunks, on the tile grid
    chunks = _split_region(100, 2000, 100, 2000, 256, 256, 11500, max_chunks=32)
    assert chunks[0] == (100, 512, 100, 512)
    assert len(chunks) == 16
    # images not tiled in X are never split
    assert _split_region(0, 500, 0, 500, 64, 500, 500, 32) == [(0, 500, 0, 500)]
    assert _split_region(0, 500, 0, 500, 0, 64, 500, 32) == [(0, 500, 0, 500)]


def test_auto_chunks_are_not_split(data_dir: Path) -> None:
    pytest.importorskip("dask")
    # each tile_size="auto" chunk is one region: one read per chunk
    with BioFile(data_dir / "CMU-1.svs", max_readers=8) as bf:
        darr = bf.to_dask(resolution=2, tile_size="auto")
        calls = _count_calls(bf)
        darr.compute()
    assert calls[0] == math.prod(darr.numblocks)


def test_few_planes_split_on_tile_grid(data_dir: Path) -> None:
    # 2 planes for 8 readers: each plane is also split into regions
    with BioFile(data_dir / "CMU-1.svs", max_readers=1) as serial:
        expected = np.asarray(serial.as_array(resolution=1)[0, 0, 0])
    with BioFile(data_dir / "CMU-1.svs", max_readers=8) as bf:
        arr = bf.as_array(resolution=1)
        calls = _count_calls(bf)
        got = np.asarray(arr[0, 0, 0])
    np.testing.assert_array_equal(got, expected)
    assert 8 < calls[0] <= 32


def test_parallel_reads_fit_in_java_heap(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workers: list[int] = []

    def spy(jobs: list, max_workers: int) -> None:
        workers.append(max_workers)
        run_parallel(jobs, max_workers)

    monkeypatch.setattr(_lazy_array, "run_parallel", spy)
    with BioFile(data_dir / "s_3_t_1_c_3_z_5.czi", max_readers=1) as serial:
        expected = np.asarray(serial.as_array())
    with BioFile(data_dir / "s_3_t_1_c_3_z_5.czi", max_readers=4) as bf:
        arr = bf.as_array()
        plane_bytes = arr.shape[-1] * arr.shape[-2] * arr.dtype.itemsize
        # room for 2 planes at a time: 2 readers
        monkeypatch.setattr(_lazy_array, "_java_heap_budget", lambda: 2 * plane_bytes)
        np.testing.assert_array_equal(np.asarray(arr), expected)
        assert workers == [2]
        # room for 1: a serial read
        monkeypatch.setattr(_lazy_array, "_java_heap_budget", lambda: plane_bytes)
        np.testing.assert_array_equal(np.asarray(arr), expected)
        assert workers == [2]


def test_extra_readers_do_not_repeat_warnings(data_dir: Path) -> None:
    path = data_dir / "s_1_t_4_c_2_z_1.lif"  # 8 planes: split across readers
    # the first open in a process can log one-time warnings (e.g. Bio-Formats 6)
    with BioFile(path):
        pass
    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append  # type: ignore[method-assign]
    logger = logging.getLogger("bffile")
    logger.addHandler(handler)
    counts, readers = [], []
    try:
        for n in (1, 4):
            records.clear()
            with BioFile(path, max_readers=n) as bf:
                if n > 1:
                    _force_overlap(bf)
                np.asarray(bf.as_array())
                readers.append(len(bf._pool.all))  # type: ignore[union-attr]
            counts.append(sum(r.levelno >= logging.WARNING for r in records))
    finally:
        logger.removeHandler(handler)
    assert readers[1] > 1  # extra readers were created
    assert counts[0] > 0  # the file does log warnings on open
    assert counts[0] == counts[1]


def test_run_parallel_without_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    # at interpreter shutdown no new threads start: the caller runs every job
    def refuse(*args: Any) -> None:
        raise RuntimeError("cannot schedule new futures after interpreter shutdown")

    monkeypatch.setattr(_reader_pool._EXECUTOR, "submit", refuse)
    threads: list[threading.Thread] = []
    run_parallel([lambda: threads.append(threading.current_thread())] * 5, 4)
    assert threads == [threading.current_thread()] * 5


def test_run_parallel_stops_after_an_error() -> None:
    ran: list[int] = []

    def job(i: int) -> Callable[[], None]:
        def run() -> None:
            if i == 0:
                raise ValueError("boom")
            ran.append(i)

        return run

    with pytest.raises(ValueError, match="boom"):
        run_parallel([job(i) for i in range(100)], 1)
    assert ran == []


def test_run_parallel_error_frees_job_data() -> None:
    class Data:
        pass

    data = Data()
    ref = weakref.ref(data)

    def fail(d: Data = data) -> None:
        raise ValueError("boom")

    gc.disable()
    try:
        try:
            run_parallel([fail] * 8, 4)
        except ValueError:
            pass
        del data, fail
        assert ref() is None  # no reference cycle keeps it until gc
    finally:
        gc.enable()
