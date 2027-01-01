"""Pool of Java readers for one file, so reads can run in parallel."""

from __future__ import annotations

import threading
import warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from concurrent.futures import Future

    from loci.formats import IFormatReader

# Helper threads for splitting one read across readers (see `run_parallel`).
_EXECUTOR = ThreadPoolExecutor(thread_name_prefix="bffile-read")


class _Held(threading.local):
    """Readers leased by the current thread, innermost last."""

    def __init__(self) -> None:
        self.readers: list[IFormatReader] = []


def core_signature(reader: IFormatReader) -> list[tuple]:
    """Core metadata fields that must match between the main and extra readers."""
    return [
        (
            c.sizeX,
            c.sizeY,
            c.sizeZ,
            c.sizeC,
            c.sizeT,
            c.pixelType,
            c.imageCount,
            str(c.dimensionOrder),
            c.rgb,
            c.interleaved,
            c.indexed,
            c.falseColor,
            c.resolutionCount,
            c.littleEndian,
        )
        for c in reader.getCoreMetadataList()  # type: ignore[attr-defined]
    ]


class ReaderPool:
    """The main reader plus up to `max_readers - 1` lazily created extra readers.

    Extra readers are created one at a time, as several at once compete for the
    disk and take longer. So `factory` is never called by two threads at once.

    Every Java call that depends on reader state (`setSeries`, `openBytes`, ...)
    must happen inside a lease, so no two threads ever share a reader.

    The pool also owns suspending (`suspend`) and reopening (`reopen`) the
    readers, so these never overlap a lease. While suspended, every lease gets
    the main reader, and extra readers stay closed until the next `reopen`.

    A read split across readers (`run_parallel`) takes one lease per job, so a
    suspend or destroy can land between its jobs. The rest of that read then
    gets the suspended main reader, which some formats can still read through
    and others raise on, or raises after a destroy. Callers must not close a
    file that another thread is still reading.
    """

    def __init__(
        self,
        main: IFormatReader,
        factory: Callable[[], IFormatReader],
        max_readers: int,
    ) -> None:
        self.main = main
        self.max_readers = max_readers
        # Shared with the BioFile's finalizer: always holds every live reader.
        self.all: list[IFormatReader] = [main]
        self._factory = factory
        self._sig = core_signature(main) if max_readers > 1 else None
        self._cond = threading.Condition()
        self._idle: deque[IFormatReader] = deque([main])  # main always leftmost
        self._suspended: list[IFormatReader] = []  # extra readers to reopen
        self._creating = False
        self._out = 0
        self._closing = False
        self._grow = max_readers > 1
        self._held = _Held()
        self.is_open = True
        self.destroyed = False

    # ------------------------------------------------------------------ leases

    @contextmanager
    def lease(self, main_only: bool = False) -> Iterator[IFormatReader]:
        """Borrow a reader for the duration of the block."""
        reader = self.acquire(main_only)
        try:
            yield reader
        finally:
            self.release(reader)

    def acquire(self, main_only: bool = False) -> IFormatReader:
        held = self._held.readers
        # Re-entrancy: a nested lease in the same thread reuses the held reader,
        # rather than waiting forever on itself.
        if main_only and any(r is self.main for r in held):
            held.append(self.main)
            return self.main
        if not main_only and held:
            held.append(held[-1])
            return held[-1]

        while True:
            reader = self._take(main_only)
            if reader is None:
                reader = self._create()
            elif any(r is reader for r in self._suspended):
                reader = self._reopen_extra(reader)
            if reader is not None:
                held.append(reader)
                return reader

    def release(self, reader: IFormatReader) -> None:
        held = self._held.readers
        held.pop()
        if any(r is reader for r in held):
            return  # still held by an outer (re-entrant) lease
        with self._cond:
            self._out -= 1
            if reader is self.main:
                self._idle.appendleft(reader)
            else:
                self._idle.append(reader)
            self._cond.notify_all()

    # --------------------------------------------------------------- lifecycle

    def suspend(self) -> None:
        """Wait for all leases, then close file handles of every reader."""
        with self._drained():
            self.is_open = False
            for r in self.all:
                if r is self.main or any(r is s for s in self._suspended):
                    continue
                try:
                    r.close(True)  # fileOnly: keep parsed state for reopenFile()
                    self._suspended.append(r)
                except Exception:
                    self._discard(r)
            self.main.close(True)

    def reopen(self) -> None:
        """Reopen the main reader; extra readers reopen when next leased."""
        with self._drained():
            self.main.reopenFile()
            self.is_open = True

    def destroy(self) -> None:
        """Wait for all leases, then close every extra reader for good.

        The main reader is left to the caller (it is still in `all`).
        """
        with self._drained():
            self.is_open = False
            self.destroyed = True
            for r in list(self.all):
                if r is not self.main:
                    self._discard(r)

    @contextmanager
    def _drained(self) -> Iterator[None]:
        if self._held.readers:
            raise RuntimeError("Cannot close a BioFile while reading from it.")
        with self._cond:
            while self._closing:
                self._cond.wait()
            self._closing = True
            try:
                while self._out or self._creating:
                    self._cond.wait()
                yield
            finally:
                self._closing = False
                self._cond.notify_all()

    # ---------------------------------------------------------------- internal

    def _take(self, main_only: bool) -> IFormatReader | None:
        """Pop an idle reader, or return None after reserving a slot to create one."""
        with self._cond:
            while True:
                if self._closing:
                    pass  # wait for the close or reopen to finish
                elif self.destroyed:
                    raise RuntimeError("File not open - call open() first")
                elif main_only or not self.is_open:
                    if self._idle and self._idle[0] is self.main:
                        self._out += 1
                        return self._idle.popleft()
                elif self._idle:
                    # Pop from the right, so extra readers are used before main.
                    self._out += 1
                    return self._idle.pop()
                elif (
                    self._grow
                    and not self._creating
                    and len(self.all) < self.max_readers
                ):
                    self._creating = True
                    return None
                self._cond.wait()

    def _create(self) -> IFormatReader | None:
        reader = None
        try:
            reader = self._factory()
            if core_signature(reader) != self._sig:
                raise RuntimeError("its core metadata differs from the main reader")
        except Exception as e:
            if self._undo_create(reader, failed=True):
                warnings.warn(
                    f"bffile: could not create an extra reader ({e}); "
                    f"continuing with {len(self.all)} reader(s).",
                    RuntimeWarning,
                    stacklevel=5,
                )
            return None
        except BaseException:  # e.g. Ctrl-C isn't a failure: keep growing
            self._undo_create(reader, failed=False)
            raise
        with self._cond:
            self._creating = False
            self.all.append(reader)
            self._out += 1
            self._cond.notify_all()  # the next one can be created
        return reader

    def _undo_create(self, reader: IFormatReader | None, failed: bool) -> bool:
        """Free a slot reserved by `_take`; True on the first failure (to warn)."""
        if reader is not None:
            with suppress(Exception):
                reader.close()
        with self._cond:
            self._creating = False
            first = failed and self._grow
            if failed:
                self._grow = False
            self._cond.notify_all()
        return first

    def _reopen_extra(self, reader: IFormatReader) -> IFormatReader | None:
        try:
            reader.reopenFile()
        except Exception:
            self._drop_leased(reader)
            return None  # fall back to another reader
        except BaseException:  # e.g. Ctrl-C: undo, then re-raise
            self._drop_leased(reader)
            raise
        with self._cond:
            self._suspended = [r for r in self._suspended if r is not reader]
        return reader

    def _drop_leased(self, reader: IFormatReader) -> None:
        """Forget a leased extra reader that couldn't be reopened."""
        with self._cond:
            self._out -= 1
            self._discard(reader)
            self._cond.notify_all()

    def _discard(self, reader: IFormatReader) -> None:
        """Close an idle or leased extra reader and forget it (caller holds _cond)."""
        self.all[:] = [r for r in self.all if r is not reader]
        self._idle = deque(r for r in self._idle if r is not reader)
        self._suspended = [r for r in self._suspended if r is not reader]
        with suppress(Exception):
            reader.close()


def run_parallel(jobs: list[Callable[[], None]], max_workers: int) -> None:
    """Run `jobs` on up to `max_workers` threads, including the calling thread.

    All threads pull from one shared queue. After an error or interrupt, the
    others stop after their current job, and the first error is raised here
    once every running job has finished.
    """
    queue = deque(jobs)
    errors: list[BaseException] = []

    def work() -> None:
        while not errors:
            try:
                job = queue.popleft()
            except IndexError:
                return
            try:
                job()
            except BaseException as e:
                errors.append(e)

    futures: list[Future[None]] = []
    for _ in range(min(len(jobs), max_workers) - 1):
        try:
            futures.append(_EXECUTOR.submit(work))
        except RuntimeError:  # interpreter shutting down: no new threads
            break
    try:
        work()
    finally:
        queue.clear()  # after an interrupt: helpers stop after their current job
        # a helper that hasn't started is cancelled; Java calls can't be stopped,
        # so wait for running ones, which hold readers and write to the output
        _wait_for_all([f for f in futures if not f.cancel()])
    if errors:
        error = errors[0]
        # drop references to the error before raising it: a cycle through this
        # frame would keep the jobs' data (e.g. the output) until garbage collection
        errors.clear()
        try:
            raise error
        finally:
            del error


def _wait_for_all(futures: list[Future[None]]) -> None:
    """Wait until every future is done, even if interrupted (e.g. a second Ctrl-C).

    An interrupt during the wait is raised once every future is done.
    """
    try:
        wait(futures)
    except BaseException:
        _wait_for_all(futures)
        raise
