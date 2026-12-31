from __future__ import annotations

import os
import sys
import warnings
import weakref
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, suppress
from dataclasses import dataclass
from functools import cache, partial
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast, overload

import jpype
import numpy as np
from ome_types import OME

from bffile._core_metadata import CoreMetadata
from bffile._series import Series

from . import _utils
from ._java_stuff import jtype_to_python, quiet_java_log, sync_java_log_level
from ._jimports import jimport
from ._reader_pool import ReaderPool

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import TracebackType
    from typing import Self

    import dask.array
    import java.lang
    import xarray as xr
    from loci.formats import ChannelFiller, IFormatReader, ImageReader, Memoizer

    from bffile._lazy_array import LazyBioArray
    from bffile._zarr import BFOmeZarrStore
    from bffile._zarr._array_store import BFArrayStore


@dataclass(frozen=True)
class ReaderInfo:
    """Information about a Bio-Formats reader class.

    Attributes
    ----------
    format : str
        Human-readable format name (e.g., "Nikon ND2").
    suffixes : tuple[str, ...]
        Supported file extensions (e.g., ("nd2", "jp2")).
    class_name : str
        Full Java class name (e.g., "ND2Reader").
    is_gpl : bool
        Whether this reader requires GPL license (True) or is BSD (False).
    """

    format: str
    suffixes: tuple[str, ...]
    class_name: str
    is_gpl: bool


# by default, .bfmemo files will go into the same directory as the file.
# users can override this with BIOFORMATS_MEMO_DIR env var
BIOFORMATS_MEMO_DIR: Path | None = None
_BFDIR = os.getenv("BIOFORMATS_MEMO_DIR")
if _BFDIR:
    BIOFORMATS_MEMO_DIR = Path(_BFDIR).expanduser().absolute()
    BIOFORMATS_MEMO_DIR.mkdir(exist_ok=True, parents=True)

# Java byte array size limit: 2^31 - 8 (leaves room for array header)
# Bio-Formats will fail with "Array size too large" if we exceed this.
# Key insight: This is a HARD limit in Java - can't be increased without JVM changes.
# Solution: Automatic tiling when reading >2GB planes (transparent to users)
MAX_JAVA_ARRAY_SIZE: int = 2**31 - 8
if _max_bytes := os.getenv("BIOFORMATS_MAX_JAVA_BYTES"):  # pragma: no cover
    try:
        MAX_JAVA_ARRAY_SIZE = int(_max_bytes)
    except ValueError:
        warnings.warn(
            f"Invalid BIOFORMATS_MAX_JAVA_BYTES: {_max_bytes!r}. "
            f"Using default {MAX_JAVA_ARRAY_SIZE}",
            stacklevel=2,
        )


# Largest side, in pixels, that ``tile_size="auto"`` groups small tiles up to.
# Chosen to balance number of requests with over-reading.
AUTO_TILE_TARGET = 512


# Readers where close(fileOnly=True) -> reopenFile() is broken in some way.
# (keyed by class name without "loci.formats.in.").
# Value is the Bio-Formats version that fixes it, or None if still broken.
# For these readers, close() fully destroys the Java reader; open() does a full
# setId() reinit (metadata parsing is skipped since it's cached on the Python side).
_BROKEN_REOPEN_READERS: dict[str, tuple[int, ...] | None] = {
    "AmiraReader": None,  # clears read-critical state unconditionally
    "BioRadSCNReader": None,  # clears pixelsOffset unconditionally
    "DicomReader": None,  # leaves currentTileStream open
    "ImarisHDFReader": None,  # leaves HDF5 handle open
    "KLBReader": (9, 0, 0),  # fixed in ome/bioformats#4496
    "SlideBook7Reader": None,  # destroys mDataLoader unconditionally
    "SVSReader": (9, 0, 0),  # fixed in ome/bioformats#4412
    "TiffDelegateReader": None,  # fails to reopen
}


class BioFile(Sequence[Series]):
    """Read image and metadata from file supported by Bioformats.

    BioFile instances must be explicitly opened before use, either by:

    1. Using a context manager: `with BioFile(path) as bf: ...`
    2. Explicitly calling `open()`: `bf = BioFile(path).open()`

    The recommended pattern is to use the context manager, which automatically
    handles opening and closing the file and cleanup of Java resources; but many usage
    patterns *will* also require explicit open/close.

    BioFile instances are thread-safe: reads from several threads are serialized
    through one Java reader, or run in parallel on up to `max_readers` readers.

    Lifecycle
    ---------
    BioFile manages the underlying Java readers (main reader, plus extra
    readers if `max_readers` > 1) through three states:

        UNINITIALIZED ── open() ──> OPEN ── close() ──> SUSPENDED
             ↑    ↑                  │ ↑                     │
             │    └── destroy() ─────┘ └──── open() ─────────┘
             └─────── destroy() ─────────────────────────────┘

    - `open()` first call: full initialization of main reader via `Java:setId()` (slow).
      If `max_readers` > 1, then extra readers are created as needed.
    - `close()`: waits for reads in progress, then releases file handles but preserves
      all parsed metadata and reader state in memory (`Java:close(fileOnly=true)`).
    - `open()` after `close()`: fast: simply reacquires the main reader's file handle
      without re-parsing. If `max_readers` > 1, extra readers are used as needed.
    - `destroy()` / `__exit__()`: waits for reads in progress, then full teardown:
      releasing all Java readers and all cached state, returning to `UNINITIALIZED`.
      `open()` can be called again but will require full re-initialization.
    - GC finalizer: equivalent to `destroy()`. Closes all readers.

    `SUSPENDED` preserves the Java reader's parsed state (format-specific
    headers, CoreMetadata, OME-XML DOM, metadata hashtable) in JVM heap,
    as well as Python-side `core_metadata()`. Only file handles are released.
    This is what enables the fast `open()` path.

    `destroy()` releases all of these, making the Java objects eligible for
    JVM garbage collection. The `BioFile` reverts to its initial state.

    Note: Don't close/destroy while another thread is reading, because
    with `max_readers` > 1, `close()` and `destroy()` only wait for the planes or
    regions being read at that moment, not for the whole read.  A read split
    across readers in another thread can then raise.

    Parameters
    ----------
    path : str or Path
        Path to file
    meta : bool, optional
        Whether to get metadata as well, by default True
    original_meta : bool, optional
        Whether to also retrieve the proprietary metadata as structured annotations in
        the OME output, by default False
    memoize : bool or int, optional
        Threshold (in milliseconds) for memoizing the reader. If the time
        required to call `reader.setId()` is larger than this number, the initialized
        reader (including all reader wrappers) will be cached in a memo file, reducing
        time to load the file on future reads. By default, this results in a hidden
        `.bfmemo` file in the same directory as the file. The `BIOFORMATS_MEMO_DIR`
        environment can be used to change the memo file directory.
        Set `memoize` to greater than 0 to turn on memoization, by default it's off.
        https://downloads.openmicroscopy.org/bio-formats/latest/api/loci/formats/Memoizer.html
    options : dict[str, bool], optional
        A mapping of option-name -> bool specifying additional reader-specific options.
        See: https://docs.openmicroscopy.org/bio-formats/latest/formats/options.html
        For example: to turn off chunkmap table reading for ND2 files, use
        `options={"nativend2.chunkmap": False}`
    channel_filler : bool or None, optional
        Whether to wrap the reader with Bio-Formats' ChannelFiller, which
        expands indexed-color data (e.g. GIF palettes) into RGB. If `True`,
        always use ChannelFiller. If `False`, never use it. If `None`
        (default), automatically apply it when the file contains true
        indexed-color data.
    max_readers : int, optional
        Maximum number of Java readers used to read pixels in parallel, by default
        1. Each Bio-Formats reader decodes on one core, so with more readers,
        reads from several threads (dask, zarr, a server) run in parallel, and
        large reads from a `LazyBioArray` are split across readers. Extra readers
        are only created when needed; each costs memory and an open file handle.
        Values of 4-8 work well. See "Parallel reads" in the usage docs.
    """

    def __init__(
        self,
        path: str | os.PathLike,
        *,
        meta: bool = True,
        original_meta: bool = False,
        memoize: int | bool = 0,
        options: dict[str, bool] | None = None,
        channel_filler: bool | None = None,
        max_readers: int = 1,
    ):
        if max_readers < 1:
            raise ValueError(f"max_readers must be >= 1, got {max_readers}")
        self._path = str(path)
        # Guards lifecycle (open/close/destroy) and ensure_open; reads use leases.
        self._lock = RLock()
        self._meta = meta
        self._original_meta = original_meta
        self._memoize = memoize
        self._options = options
        self._channel_filler = channel_filler
        self._max_readers = int(max_readers)

        # Reader pool, finalizer, and main reader created in open()
        self._pool: ReaderPool | None = None
        self._ensure_open_count = 0
        self._ensure_open_close = False
        # optimal (height, width) tile size per (series, resolution)
        self._tile_cache: dict[tuple[int, int], tuple[int, int]] = {}
        self._java_reader: Memoizer | ChannelFiller | ImageReader | None = None
        # 2D structure: list[series][resolution]
        self._core_meta_list: list[list[CoreMetadata]] | None = None
        self._cached_ome_meta: OME | None = None
        self._cached_ome_xml: str | None = None
        self._finalizer: weakref.finalize | None = None
        self._suspended: bool = False

    def __getstate__(self) -> dict:
        """Pickle support — save constructor args, cached metadata, and state."""
        return {
            "path": self._path,
            "meta": self._meta,
            "original_meta": self._original_meta,
            "memoize": self._memoize,
            "options": self._options,
            "channel_filler": self._channel_filler,
            "max_readers": self._max_readers,
            "core_meta_list": self._core_meta_list,
            "cached_ome_meta": self._cached_ome_meta,
            "cached_ome_xml": self._cached_ome_xml,
            "was_open": self._java_reader is not None and not self._suspended,
        }

    def __setstate__(self, state: dict) -> None:
        """Pickle support — reconstruct with cached metadata, match state."""
        self.__init__(  # type: ignore[misc]
            path=state["path"],
            meta=state["meta"],
            original_meta=state["original_meta"],
            memoize=state["memoize"],
            options=state["options"],
            channel_filler=state["channel_filler"],
            max_readers=state.get("max_readers", 1),
        )
        self._core_meta_list = state["core_meta_list"]
        self._cached_ome_meta = state["cached_ome_meta"]
        self._cached_ome_xml = state.get("cached_ome_xml")
        if state["was_open"]:
            self.open()

    def core_metadata(self, series: int = 0, resolution: int = 0) -> CoreMetadata:
        """Get metadata for specified series and resolution.

        Parameters
        ----------
        series : int, optional
            Series index, by default 0
        resolution : int, optional
            Resolution level (0 = full resolution), by default 0.  Negative indexing
            supported (e.g., -1 = lowest resolution).

        Returns
        -------
        CoreMetadata
            Metadata for the specified series and resolution

        Raises
        ------
        RuntimeError
            If file is not open
        IndexError
            If series or resolution index is out of bounds

        Notes
        -----
        Resolution support is included for future compatibility, but currently
        only resolution 0 (full resolution) is exposed in the public API.
        """
        if self._core_meta_list is None:
            raise RuntimeError("File not open - call open() first")
        if series < 0 or series >= len(self._core_meta_list):
            raise IndexError(
                f"Series index {series} out of range "
                f"(file has {len(self._core_meta_list)} series)"
            )
        n_res = len(self._core_meta_list[series])
        resolution = _normalize_resolution(resolution, n_res)
        return self._core_meta_list[series][resolution]

    def global_metadata(self) -> Mapping[str, Any]:
        """Return the global metadata as a dictionary.

        This includes all metadata that is not specific to a particular series or
        resolution. The exact contents will depend on the file and reader, but may
        include things like instrument information, acquisition settings, and other
        annotations.

        Returns
        -------
        Mapping[str, Any]
            Global metadata key-value pairs

        Raises
        ------
        RuntimeError
            If file is not open
        """
        with self._lease(main=True) as reader:
            meta = reader.getGlobalMetadata()
            return {str(k): jtype_to_python(v) for k, v in meta.items()}

    def open(self) -> Self:
        """Open file and initialize reader, or re-open if previously closed.

        On first call, performs full initialization (`setId`). If the file
        was previously closed via `close()`, reopens cheaply by reacquiring
        only the file handle without re-parsing.

        Safe to call multiple times — no-op if already open.

        Returns
        -------
        Self
            Returns `self` for method chaining.

        Examples
        --------
        ```python
        # Method chaining
        bf = BioFile(path).open()

        # Or two lines
        bf = BioFile(path)
        bf.open()
        ```

        See Also
        --------
        ensure_open : Context manager that restores previous state on exit
        """
        with self._lock:
            if self._java_reader is not None and not self._suspended:
                return self  # Already open

            sync_java_log_level()  # pick up changes to the Python log level

            if self._suspended:
                if self._pool is not None:
                    # Fast path: reacquire file handle only
                    try:
                        self._pool.reopen()
                    except Exception:
                        self.destroy()
                        raise
                    self._suspended = False
                    return self
                # Reader was fully closed (e.g. a format in _BROKEN_REOPEN_READERS)
                # fall through to full init.
                # _core_meta_list is preserved so metadata parsing will be skipped
                self._suspended = False

            # Full initialization (first open, or after full close)
            wrappers = []
            if self._channel_filler is True:
                wrappers.append("ChannelFiller")
            if self._memoize > 0:
                wrappers.append("Memoizer")
            r = _configure_reader(
                jimport("loci.formats.ImageReader")(),
                wrappers,
                memoize=self._memoize,
                options=self._options,
            )
            if self._meta:
                r.setMetadataStore(self._create_ome_meta())
            if self._original_meta:
                r.setOriginalMetadataPopulated(True)

            try:
                r.setId(self._path)

                # Auto-detect: wrap with ChannelFiller for true indexed color
                if (
                    self._channel_filler is None
                    and r.isIndexed()
                    and not r.isFalseColor()
                ):
                    ChannelFiller = jimport("loci.formats.ChannelFiller")
                    r = ChannelFiller(r)
                    r.setId(self._path)

                # Skip Java metadata parsing if we already have cached metadata
                # (e.g. restored from pickle)
                if self._core_meta_list is None:
                    self._core_meta_list = self._get_core_metadata(r)
            except Exception:  # pragma: no cover
                with suppress(Exception):
                    r.close()
                raise

            self._java_reader = r
            self._pool = ReaderPool(
                r,
                partial(_make_extra_reader, r, self._path, self._options),
                self._max_readers,
            )
            # must not reference self.  `pool.all` always lists every live reader.
            self._finalizer = weakref.finalize(
                self, _close_java_readers, self._pool.all
            )
        return self

    def ensure_open(self) -> _EnsureOpenContext:
        """Context manager that temporarily opens the file if closed.

        Opens the file if needed, then on exit: suspends if it started closed
        (uninitialized or suspended), or leaves open if it started open. This
        allows temporary access without disrupting the caller's file state.

        Note: "closed" encompasses both uninitialized and suspended states.
        Files starting uninitialized will end suspended (not destroyed).

        Returns
        -------
        _EnsureOpenContext
            Context manager that restores open/closed state on exit.

        Examples
        --------
        ```python
        bf = BioFile(path)

        # Started uninitialized -> ends suspended
        with bf.ensure_open():
            data = bf.read_plane()
        assert bf.suspended  # not destroyed

        # Started open -> stays open
        bf.open()
        with bf.ensure_open():
            data = bf.read_plane()
        assert not bf.closed
        ```
        """
        return _EnsureOpenContext(self)

    def close(self) -> None:
        """Close file handles while preserving reader state for fast reopen.

        Releases the underlying file handle via Java `close(fileOnly=true)`
        but keeps all parsed metadata and reader state in memory. A subsequent
        `open()` call will cheaply reacquire the file handle.

        For bioformats readers with *known* file-handle leaks (e.g. HDF5-based formats),
        this falls back to a full close that destroys the Java reader while still
        preserving cached Python metadata. Reopening these formats requires
        full re-initialization via ``setId()``.

        Metadata remains accessible via `core_metadata()` and `len()`
        while the file is closed.

        Safe to call multiple times — no-op if already closed.
        """
        with self._lock:
            if self._java_reader is not None and not self._suspended:
                if self._needs_full_close() or self._pool is None:
                    self._destroy_readers()
                else:
                    self._pool.suspend()  # close(fileOnly=True) on every reader
                self._suspended = True

    def destroy(self) -> None:
        """Full cleanup — release all Java resources and cached state.

        Releases the Java reader and all parsed metadata, returning to
        UNINITIALIZED. `open()` can be called again but will require full
        re-initialization (slow path). The GC finalizer calls this
        automatically if not called explicitly.

        Safe to call multiple times or from any state.
        """
        with self._lock:
            self._destroy_readers()
            self._core_meta_list = None
            self._tile_cache.clear()
            self._suspended = False

    def _destroy_readers(self) -> None:
        """Wait for running reads, then close every Java reader for good."""
        if self._pool is not None:
            self._pool.destroy()  # closes extra readers
            self._pool = None
        if self._finalizer is not None:
            self._finalizer()  # closes the main reader
            self._finalizer = None
        self._java_reader = None

    def as_array(self, series: int = 0, resolution: int = 0) -> LazyBioArray:
        """Return a lazy numpy-compatible array that reads data on-demand.

        The returned array behaves like a numpy array but reads data from disk
        only when indexed. Use it just like a numpy array - any indexing operation
        will read only the requested planes or sub-regions, not the entire dataset.

        Supports integer and slice indexing on all dimensions. The array also
        implements the `__array__()` protocol for seamless numpy integration.

        Parameters
        ----------
        series : int, optional
            Series index, by default 0
        resolution : int, optional
            Resolution level (0 = full resolution), by default 0.  Negative indexing
            supported (e.g., -1 = lowest resolution).

        Returns
        -------
        LazyBioArray
            Lazy array in (T, C, Z, Y, X) or (T, C, Z, Y, X, rgb) format

        Examples
        --------
        Index like a numpy array - only reads what you request:

        >>> with BioFile("image.nd2") as bf:
        ...     arr = bf.as_array()  # No data read yet
        ...
        ...     # Read single plane (t=0, c=0, z=2)
        ...     plane = arr[0, 0, 2]  # Only this plane read from disk
        ...
        ...     # Read all timepoints for one channel/z
        ...     timeseries = arr[:, 0, 2]  # Reads T planes
        ...
        ...     # Read sub-region across entire volume
        ...     roi = arr[:, :, :, 100:200, 50:150]  # Reads 100x50 sub-regions
        ...
        ...     # Materialize entire dataset (two equivalent ways)
        ...     full_data = arr[:]  # Using slice notation
        ...     full_data = np.array(arr)  # Using numpy conversion

        Notes
        -----
        BioFile must remain open while using the array. Multiple arrays can
        coexist, each reading from their own series independently.

        Planes >2GB automatically use tiled reading (transparent, ~20% slower).
        """
        from bffile._lazy_array import LazyBioArray

        meta0 = self.core_metadata(series)  # validates series
        resolution = _normalize_resolution(resolution, meta0.resolution_count)
        return LazyBioArray(self, series, resolution)

    @overload
    def to_zarr_store(
        self,
        series: Literal[None] = ...,
        *,
        tile_size: tuple[int, int] | Literal["auto"] | None = ...,
    ) -> BFOmeZarrStore: ...
    @overload
    def to_zarr_store(
        self,
        series: int,
        resolution: int = ...,
        *,
        tile_size: tuple[int, int] | Literal["auto"] | None = ...,
    ) -> BFArrayStore: ...
    def to_zarr_store(
        self,
        series: int | None = None,
        resolution: int = 0,
        *,
        tile_size: tuple[int, int] | Literal["auto"] | None = None,
    ) -> BFOmeZarrStore | BFArrayStore:
        """Return a zarr v3 group store containing all series and resolutions.

        Creates an OME-ZARR group structure following NGFF v0.5 specification,
        with full hierarchy including all series and resolution levels. Useful
        for tools like napari that expect complete OME-ZARR groups.

        Directory structure::

            root/
            ├── zarr.json (group metadata)
            ├── OME/
            │   ├── zarr.json (series list)
            │   └── METADATA.ome.xml (raw OME-XML)
            ├── 0/ (series 0 - multiscales group)
            │   ├── zarr.json (multiscales metadata with axes/datasets)
            │   ├── 0/ (full resolution)
            │   │   ├── zarr.json (array metadata)
            │   │   └── c/... (chunk data)
            │   └── 1/ (downsampled, if exists)
            └── 1/ (series 1, if exists)

        Parameters
        ----------
        series : int, optional
            If provided, only return the specified series and resolution as a single
            array store. By default, returns the full group store with all series and
            resolutions.
        resolution : int, optional
            Resolution level (0 = full resolution), by default 0.  Negative indexing
            supported (e.g., -1 = lowest resolution).
        tile_size : tuple[int, int] or "auto", optional
            If provided, Y and X are chunked into tiles of this size instead of
            full planes. RGB chunks hold all samples (see `BFArrayStore`).
            If "auto", tiles follow the reader's optimal tile size, grouped up to
            512 pixels a side.

        Returns
        -------
        BFOmeZarrStore
            Read-only zarr v3 Store containing the full file hierarchy.

        Examples
        --------
        Open as zarr group and access arrays:

        >>> import zarr
        >>> with BioFile("image.nd2") as bf:
        ...     group = zarr.open_group(bf.to_zarr_store(), mode="r")
        ...     # Access first series, full resolution
        ...     arr = group["0/0"]
        ...     data = arr[0, 0, 0]
        ...
        ...     # Check multiscales metadata
        ...     print(group["0"].attrs["ome"]["multiscales"])
        ...
        ...     # Save to disk
        ...     bf.to_zarr_store().save("output.ome.zarr")

        Notes
        -----
        - For single array access, prefer `as_array().to_zarr_store()` (simpler)
        - This creates the full hierarchy needed for multi-series/multi-resolution
          visualization tools
        - Conforms to NGFF v0.5 specification
        """
        if series is None:
            from bffile._zarr._group_store import BFOmeZarrStore

            if rdr_name := self._reader_class_name:
                if rdr_name.removeprefix("loci.formats.in.") in _BROKEN_REOPEN_READERS:
                    # Eagerly cache ome_metadata so it survives suspension
                    _ = self.ome_metadata
            return BFOmeZarrStore(self, tile_size=tile_size)

        lazy = self.as_array(series=series, resolution=resolution)
        return lazy.to_zarr_store(tile_size=tile_size)

    def to_dask(
        self,
        series: int = 0,
        resolution: int = 0,
        *,
        chunks: str | tuple = "auto",
        tile_size: tuple[int, int] | Literal["auto"] | None = None,
    ) -> dask.array.Array:
        """Create dask array for lazy computation on Bio-Formats data.

        Returns a dask array in TCZYX[r] order that wraps a
        [`LazyBioArray`][bffile.LazyBioArray]. Chunks are read in parallel on
        up to `max_readers` Java readers.

        Parameters
        ----------
        series : int, optional
            Series index to read from, by default 0
        resolution : int, optional
            Resolution level (0 = full resolution), by default 0.  Negative indexing
            supported (e.g., -1 = lowest resolution).
        chunks : str or tuple, default "auto"
            Chunk specification. Examples:
            - "auto": Let dask decide (default)
            - (1, 1, 1, -1, -1): Full Y,X planes per T,C,Z
            - (1, 1, 1, 512, 512): 512x512 tiles
            Mutually exclusive with tile_size.
        tile_size : tuple[int, int] or "auto", optional
            Tile-based chunking for Y,X dimensions (T,C,Z get chunks of 1).
            - (512, 512): Use 512x512 tiles
            - "auto": tiles follow the reader's optimal tile size, grouped
              up to 512 pixels a side.
            Mutually exclusive with chunks.

        Returns
        -------
        dask.array.Array
            Dask array that reads data on-demand. Shape is (T, C, Z, Y, X) or
            (T, C, Z, Y, X, rgb) for RGB images.

        Raises
        ------
        ValueError
            If both chunks and tile_size are specified

        Examples
        --------
        >>> with BioFile("image.nd2") as bf:
        ...     darr = bf.to_dask(chunks=(1, 1, 1, -1, -1))
        ...     result = darr.mean(axis=2).compute()  # Z-projection

        Notes
        -----
        - BioFile must remain open during computation
        - Use `BioFile(max_readers=N)` to read chunks in parallel with dask's
          threaded scheduler
        """
        lazy_arr = self.as_array(series=series, resolution=resolution)
        return lazy_arr.to_dask(chunks=chunks, tile_size=tile_size)

    def to_xarray(self, series: int = 0, resolution: int = 0) -> xr.DataArray:
        """Return xarray.DataArray for specified series and resolution.

        The returned DataArray has `.dims` and `.coords` attributes populated according
        to the metadata. Dimension and coord names will be one of: `TCZYXS`, where `S`
        represents the RGB/RGBA channels if present. The parsed `ome_types.OME` object
        is also available in the `.attrs['ome_metadata']` attribute of the DataArray.

        Parameters
        ----------
        series : int, optional
            Series index to read from, by default 0
        resolution : int, optional
            Resolution level (0 = full resolution), by default 0.  Negative indexing
            supported (e.g., -1 = lowest resolution).
        """
        return self.as_array(series=series, resolution=resolution).to_xarray()

    @property
    def closed(self) -> bool:
        """Return True if the file is currently closed (uninitialized or suspended)."""
        return self._java_reader is None or self._suspended

    @property
    def suspended(self) -> bool:
        """Return True if the file is currently suspended (closed but not destroyed).

        "Suspended" means:
        - we have previously opened the file and parsed the metadata
        - we retain the initialized Java reader and its state in the JVM
        - but we have released the file handles to free up system resources
        """
        return self._java_reader is not None and self._suspended

    @property
    def filename(self) -> str:
        """Return name of file handle."""
        return self._path

    @property
    def ome_xml(self) -> str:
        """Return plain OME XML string."""
        if self._cached_ome_xml is None:
            with self._lease(main=True) as reader:
                if store := reader.getMetadataStore():
                    try:
                        # get metadatastore can return various types of objects,
                        # only the OME pyramidal metadata has dumpXML method,
                        # (but it's also the most common case here and only useful
                        # one) so just warn on error and return empty string.
                        self._cached_ome_xml = str(store.dumpXML())  # pyright: ignore
                    except Exception as e:
                        warnings.warn(
                            f"Failed to retrieve OME XML: {e}",
                            RuntimeWarning,
                            stacklevel=2,
                        )
            if self._cached_ome_xml is None:
                self._cached_ome_xml = ""
        return self._cached_ome_xml

    @property
    def ome_metadata(self) -> OME:
        """Return [`ome_types.OME`][] object parsed from OME XML."""
        if self._cached_ome_meta is None:
            if not (omx_xml := self.ome_xml):  # pragma: no cover (not sure if possible)
                self._cached_ome_meta = OME()
            else:
                xml = _utils.clean_ome_xml_for_known_issues(omx_xml)
                self._cached_ome_meta = OME.from_xml(xml)
        return self._cached_ome_meta

    def __enter__(self) -> Self:
        """Enter context manager - ensures file is open."""
        self.open()  # Idempotent, so safe to call
        return self

    def __exit__(self, *_args: Any) -> None:
        """Exit context manager — full resource cleanup, including the Java reader."""
        self.destroy()

    def __len__(self) -> int:
        """Return the number of series in the file."""
        if self._core_meta_list is None:
            raise RuntimeError("File not open - call open() first")
        return len(self._core_meta_list)

    def series_count(self) -> int:
        """Return the number of series in the file (same as [`__len__`][bffile.BioFile.__len__])."""  # noqa: E501
        return len(self)

    @overload
    def __getitem__(self, index: int) -> Series: ...
    @overload
    def __getitem__(self, index: slice) -> list[Series]: ...
    def __getitem__(self, index: int | slice) -> Series | list[Series]:
        """Return a [`Series`][bffile.Series] proxy for the given index.

        Parameters
        ----------
        index : int | slice
            Series index or slice of series indices to retrieve
        """
        if isinstance(index, int):
            return self._get_series(index)
        elif isinstance(index, slice):
            return [self._get_series(i) for i in range(*index.indices(len(self)))]
        raise TypeError(f"Invalid index type: {type(index)}")  # pragma: no cover

    def used_files(self, *, metadata_only: bool = False) -> list[str]:
        """Return complete list of files needed to open this dataset.

        Parameters
        ----------
        metadata_only : bool, optional
            If True, only return files that do not contain pixel data (e.g., metadata,
            companion files, etc...), by default `False`.
        """
        with self._lease(main=True) as reader:
            return [str(x) for x in reader.getUsedFiles(metadata_only) or ()]

    def lookup_table(self, series: int = 0) -> np.ndarray | None:
        """Return the color lookup table for an indexed-color series.

        Parameters
        ----------
        series : int, optional
            Series index, by default 0.

        Returns
        -------
        np.ndarray | None
            Array of shape `(N, 3)` with RGB values for each pixel index,
            or None if the series is not indexed.

        Examples
        --------

        To convert this object to a [`cmap.Colormap`][]:

        ``python
        import cmap
        from bffile import BioFile

        with BioFile("indexed_image.ome.tiff") as bf:
            lut = bf.lookup_table()
            if lut is not None:
                colormap = cmap.Colormap(lut / lut.max())  # Normalize to [0, 1]
        ``
        """
        # `is_indexed` is a bit of a misnomer here (but bioformats uses it)
        # it really means "a LUT exists", not "the image is palette-based"
        #   - True palette images (GIF, indexed PNG) → is_indexed=True, is_rgb=False
        #   - Fluorescence with display LUT (ND2, CZI) → is_indexed=True, is_rgb=False
        #   - Plain grayscale (basic TIFF, no LUT) → is_indexed=False, is_rgb=False
        #   - RGB images → is_indexed=False, is_rgb=True
        if not self.core_metadata(series).is_indexed:
            return None

        with self._lease(main=True) as reader:
            reader.setSeries(series)
            # Many readers require at least one openBytes call before LUT is available
            reader.openBytes(0, 0, 0, 1, 1)
            if (lut := reader.get16BitLookupTable()) is not None:
                return np.asarray(lut, dtype=np.uint16).T
            if (lut := reader.get8BitLookupTable()) is not None:
                return np.asarray(lut, dtype=np.uint8).T
        return None

    def __iter__(self) -> Iterator[Series]:
        """Iterate over all series in the file."""
        for i in range(len(self)):
            yield self[i]

    def __repr__(self) -> str:
        name = Path(self._path).name
        if self.closed:
            return f"BioFile('{name}', closed)"
        return f"BioFile('{name}', {len(self)} series)"

    def read_plane(
        self,
        t: int = 0,
        c: int = 0,
        z: int = 0,
        y: slice | None = None,
        x: slice | None = None,
        series: int = 0,
        resolution: int = 0,
        buffer: np.ndarray | None = None,
    ) -> np.ndarray:
        """Read a single plane or sub-region directly from Bio-Formats.

        Low-level method wrapping Bio-Formats' `openBytes()` API. Provides
        fine-grained control for reading specific planes or rectangular
        sub-regions. Most users should use `as_array()` or `to_dask()` instead.

        Thread-safe: concurrent calls run in parallel on up to `max_readers`
        Java readers.

        Parameters
        ----------
        t : int, optional
            Time index, by default 0
        c : int, optional
            Channel index, by default 0
        z : int, optional
            Z-slice index, by default 0
        y : slice, optional
            Y-axis slice (default: full height). Example: `slice(100, 200)`
        x : slice, optional
            X-axis slice (default: full width). Example: `slice(50, 150)`
        series : int, optional
            Series index, by default 0
        resolution : int, optional
            Resolution level (0 = full resolution), by default 0.  Negative indexing
            supported (e.g., -1 = lowest resolution).
        buffer : np.ndarray, optional
            Pre-allocated buffer for efficient reuse in loops

        Returns
        -------
        np.ndarray
            Shape (height, width) for grayscale or (height, width, rgb) for RGB

        Examples
        --------
        >>> with BioFile("image.nd2") as bf:
        ...     plane = bf.read_plane(t=0, c=1, z=5)
        ...     roi = bf.read_plane(y=slice(200, 300), x=slice(200, 300))

        See Also
        --------
        as_array : Create a numpy-compatible lazy array
        to_dask : Create a dask array for lazy loading
        """
        n_res = self.core_metadata(series).resolution_count  # validates series
        resolution = _normalize_resolution(resolution, n_res)
        meta = self.core_metadata(series, resolution)
        shape = meta.shape

        # Handle default slices
        y = y if y is not None else slice(0, shape.y)
        x = x if x is not None else slice(0, shape.x)

        with self._lease() as reader:
            reader.setSeries(series)
            reader.setResolution(resolution)
            im = self._read_plane(reader, meta, t, c, z, y, x)

        # If buffer provided, copy into it (for reuse in loops)
        if buffer is not None:
            buffer[:] = im
            return buffer

        return im

    # ========================== static methods ==========================

    @staticmethod
    def bioformats_version() -> str:
        """Get the version of Bio-Formats."""
        Version = jimport("loci.formats.FormatTools")
        return str(getattr(Version, "VERSION", "unknown"))

    @staticmethod
    def bioformats_maven_coordinate() -> str:
        """Return the Maven coordinate used to load Bio-Formats.

        This was either provided via the `BIOFORMATS_VERSION` environment variable, or
        is the default value, in format "groupId:artifactId:version",
        See <https://mvnrepository.com/artifact/org.openmicroscopy/formats-gpl> for
        available versions (<https://mvnrepository.com/artifact/ome/formats-gpl> for
        versions before 9.0).
        """
        from ._java_stuff import MAVEN_COORDINATE

        return MAVEN_COORDINATE

    @staticmethod
    @cache
    def list_supported_suffixes() -> set[str]:
        """List all file suffixes supported by the available readers."""
        reader = jimport("loci.formats.ImageReader")()
        return {str(x) for x in reader.getSuffixes()}

    @staticmethod
    @cache
    def list_available_readers() -> list[ReaderInfo]:
        """List all available Bio-Formats readers.

        Returns
        -------
        list[ReaderInfo]
            Information about each available reader, including:

            - format: human-readable format name (e.g., "Nikon ND2")
            - suffixes: supported file extensions (e.g., ("nd2", "jp2"))
            - class_name: full Java class name (e.g., "ND2Reader")
            - is_gpl: whether this reader requires GPL license (True) or is BSD (False)
        """
        ImageReader = jimport("loci.formats.ImageReader")
        temp_reader = ImageReader()
        try:
            formats = []
            for reader in temp_reader.getReaders():
                reader_cls = cast("java.lang.Class", reader.getClass())  # type: ignore
                class_name = str(reader_cls.getName()).removeprefix("loci.formats.in.")

                # Detect license from JAR file name
                # GPL readers come from formats-gpl-X.X.X.jar
                # BSD readers come from formats-bsd-X.X.X.jar
                is_gpl = True
                with suppress(Exception):
                    protection_domain = reader_cls.getProtectionDomain()
                    if (code_source := protection_domain.getCodeSource()) is not None:
                        location = str(code_source.getLocation())
                        is_gpl = "formats-gpl-" in location.split("/")[-1]

                formats.append(
                    ReaderInfo(
                        format=str(reader.getFormat()),
                        suffixes=tuple(str(s) for s in reader.getSuffixes()),
                        class_name=class_name,
                        is_gpl=is_gpl,
                    )
                )

            return formats
        finally:
            temp_reader.close()

    # ========================== Internal methods ==========================

    def _ensure_java_reader(self) -> Memoizer | ChannelFiller | ImageReader:
        """Return the native reader, raising if not open.

        Not safe to use while other threads read: use `_lease` instead.
        """
        if self._java_reader is None:
            raise RuntimeError("File not open - call open() first")
        return self._java_reader

    def _lease(self, main: bool = False) -> AbstractContextManager[IFormatReader]:
        """Borrow a Java reader for exclusive use (`main=True`: the main reader).

        Use the main reader for metadata, which only it has (e.g. the OME store).
        """
        if (pool := self._pool) is None:
            raise RuntimeError("File not open - call open() first")
        return pool.lease(main)

    @property
    def _reader_class_name(self) -> str | None:
        """Return the class name of the underlying format reader.

        Unwraps through wrappers via getReader() (ReaderWrapper → ImageReader →
        format delegate). Returns None if the file is not open.
        """
        if (reader := self._java_reader) is None:
            return None
        # getReader() is defined on ReaderWrapper (returns wrapped reader)
        # and ImageReader (returns active format delegate).
        # Leaf FormatReader subclasses don't have it, so we stop there.
        while hasattr(reader, "getReader"):
            reader = reader.getReader()  # pyright: ignore[reportAttributeAccessIssue]
        reader_class = cast("java.lang.Class", reader.getClass())  # type: ignore
        return str(reader_class.getName())

    def _needs_full_close(self) -> bool:
        """Whether the current reader has a known fileOnly close bug."""
        if (class_name := self._reader_class_name) is None:
            return False
        class_name = class_name.removeprefix("loci.formats.in.")
        if class_name not in _BROKEN_REOPEN_READERS:
            return False
        if (fixed_in := _BROKEN_REOPEN_READERS[class_name]) is None:
            return True  # broken, no upstream fix yet
        try:
            return _ver(self.bioformats_version()) < fixed_in
        except ValueError:
            return False

    def _get_core_metadata(self, reader: IFormatReader) -> list[list[CoreMetadata]]:
        """Parse flat CoreMetadata list into 2D structure.

        Bio-Formats returns metadata as a flat list where entries are organized
        as: [series0_res0, series0_res1, ..., series1_res0, series1_res1, ...].
        The first entry of each series has resolution_count set to indicate how
        many resolution levels that series has.
        """
        # Cache metadata in 2D structure: list[series][resolution]
        # Bio-Formats returns a flat list where the first entry of each
        # series has resolutionCount set. We parse this into 2D.
        flat_list = [CoreMetadata.from_java(x) for x in reader.getCoreMetadataList()]

        result: list[list[CoreMetadata]] = []
        i = 0
        while i < len(flat_list):
            resolution_count = flat_list[i].resolution_count
            result.append(flat_list[i : i + resolution_count])
            i += resolution_count
        return result

    def get_thumbnail(
        self,
        series: int = 0,
        *,
        t: int = 0,
        c: int = 0,
        z: int | None = None,
        max_thumbnail_size: int | tuple[int, int] = 128,
        max_read_size: int = 4096,
    ) -> np.ndarray:
        """Get thumbnail image for specified series.

        Returns a downsampled version of the specified plane from the specified series,
        channel, timepoint, and z-slice (default: central slice). The thumbnail is
        scaled to fit within `max_thumbnail_size` pixels while maintaining aspect ratio.

        This method reads the _lowest_ resolution level available for the series, and
        then downsamples it to create the thumbnail. If the lowest resolution is still
        larger than `max_read_size`, it will read a centered sub-region of the lowest
        resolution, no greater than `max_read_size` in either dimension.

        !!! note
            For stability and performance, this does *not* use the java openThumbBytes
            API.

        Parameters
        ----------
        series : int, optional
            Series index to get thumbnail from, by default 0
        t : int, optional
            Time index for thumbnail plane, by default 0
        c : int, optional
            Channel index for thumbnail plane, by default 0
        z : int | None, optional
            Z-slice index for thumbnail plane, by default None (take the central slice)
        max_thumbnail_size : int | tuple[int, int], optional
            Maximum thumbnail size. If int, limits both width and height to this value.
            If tuple, interpreted as ``(max_width, max_height)``.
        max_read_size : int, optional
            Maximum dimension size to read directly from Bio-Formats before switching.
            If this is lower than the size of the full plane, the image will be cropped.
            Decrease for speed, increase for field of view.

        Returns
        -------
        np.ndarray
            Thumbnail image as numpy array with shape (H, W) for grayscale or
            (H, W, RGB) for RGB images.
        """
        # Get lowest resolution of requested series + downscale
        low_res = self.core_metadata(series=series).resolution_count - 1
        low_meta = self.core_metadata(series=series, resolution=low_res)
        sy, sx = low_meta.shape.y, low_meta.shape.x

        # Cap read size if lowest resolution is still large
        if sy > max_read_size or sx > max_read_size:
            scale = max(sy / max_read_size, sx / max_read_size)
            read_h = max(1, round(sy / scale))
            read_w = max(1, round(sx / scale))
            y_start = (sy - read_h) // 2
            x_start = (sx - read_w) // 2
        else:
            read_h, read_w = sy, sx
            y_start, x_start = 0, 0

        tz = low_meta.shape.z // 2 if z is None else z
        with self._lease() as reader:
            reader.setSeries(series)
            reader.setResolution(low_res)
            img = self._read_plane_direct(
                reader, low_meta, t, c, tz, y_start, x_start, read_h, read_w
            )

        target_x, target_y = _thumbnail_target_size(sx, sy, max_size=max_thumbnail_size)
        return _resize_thumbnail(img, target_h=target_y, target_w=target_x)

    def _get_series(self, index: int) -> Series:
        """Internal method to get a Series with index validation."""
        n = len(self)  # also validates open state
        if index < 0:
            index += n
        if index < 0 or index >= n:
            raise IndexError(f"Series index {index} out of range (file has {n} series)")
        from bffile._series import Series

        return Series(self, index)

    def _read_plane(
        self,
        reader: IFormatReader,
        meta: CoreMetadata,
        t: int,
        c: int,
        z: int,
        y: slice,
        x: slice,
    ) -> np.ndarray:
        """Fast plane reading for hot path (internal use only).


        This method skips all validation, metadata lookups, and series/resolution
        setting, assuming they've been done once before entering a tight loop.

        It *does*, however, dispatch to tiled or direct read based on plane size.
        (Note: users have full power to control tiling via slicing into LazyBioArray,
        or by using to_dask()... this is just a safety net for requests that would
        exceed Java limits.)
        """
        shape = meta.shape
        y_start, y_stop, _ = y.indices(shape.y)
        x_start, x_stop, _ = x.indices(shape.x)

        height = y_stop - y_start
        width = x_stop - x_start
        plane_bytes = height * width * meta.dtype.itemsize * meta.shape.rgb

        if plane_bytes > MAX_JAVA_ARRAY_SIZE:
            return self._read_plane_tiled(
                reader, meta, t, c, z, y_start, x_start, height, width
            )
        return self._read_plane_direct(
            reader, meta, t, c, z, y_start, x_start, height, width
        )

    def _read_plane_direct(
        self,
        reader: IFormatReader,
        meta: CoreMetadata,
        t: int,
        c: int,
        z: int,
        y_start: int,
        x_start: int,
        height: int,
        width: int,
    ) -> np.ndarray:
        """Read plane directly (fast path for <2GB planes)."""
        n_rgb = meta.shape.rgb
        dtype = meta.dtype
        idx = reader.getIndex(z, c, t)
        java_buffer = reader.openBytes(idx, x_start, y_start, width, height)
        im = np.frombuffer(memoryview(java_buffer), dtype)  # type: ignore
        return _reshape_image_buffer(
            im,
            dtype=dtype,
            height=height,
            width=width,
            rgb=n_rgb,
            interleaved=meta.is_interleaved,
        )

    def _calculate_tile_height(self, meta: CoreMetadata, region_width: int) -> int:
        """Calculate max rows per tile respecting Java array limit and heap space.

        Uses full-width rows (no X tiling) to minimize openBytes() calls.
        """
        row_bytes = region_width * meta.dtype.itemsize * meta.shape.rgb

        # Constraint 1: Java's max byte array size
        tile_height = MAX_JAVA_ARRAY_SIZE // row_bytes

        # Constraint 2: Available heap (with 80% safety margin), shared by up to
        # `max_readers` concurrent reads
        max_heap_rows = _java_heap_budget() // self._max_readers // row_bytes

        return max(1, min(tile_height, max_heap_rows))

    def _auto_tile_size(self, series: int, resolution: int) -> tuple[int, int]:
        """Return the (Y, X) tile size used by ``tile_size="auto"``.

        Bio-Formats decodes whole native tiles (or strips), so chunks aligned to
        them avoid decoding a tile more than once. Each side is the reader's
        optimal tile size, grouped by whole tiles up to `AUTO_TILE_TARGET` and
        clipped to the image size.

        Readers without native tiles report FormatReader's default, a ~1 MiB
        full-width strip, so their chunks are bands of whole strips. This keeps
        chunks small for any plane size; readers that decode the whole plane for
        any region (e.g. compressed ND2) decode it once per band.
        """
        resolution = _normalize_resolution(
            resolution, self.core_metadata(series).resolution_count
        )
        shape = self.core_metadata(series, resolution).shape
        th, tw = self._optimal_tile_size(series, resolution)
        # FormatReader's default optimal height is 0 for very wide images
        th, tw = max(1, th), max(1, tw)
        return (
            min(th * max(1, AUTO_TILE_TARGET // th), shape.y),
            min(tw * max(1, AUTO_TILE_TARGET // tw), shape.x),
        )

    def _optimal_tile_size(self, series: int, resolution: int) -> tuple[int, int]:
        """Return the reader's (cached) optimal `(height, width)` tile size."""
        key = (series, resolution)
        if (size := self._tile_cache.get(key)) is None:
            with self.ensure_open(), self._lease(main=True) as reader:
                reader.setSeries(series)
                reader.setResolution(resolution)
                size = (
                    int(reader.getOptimalTileHeight()),
                    int(reader.getOptimalTileWidth()),
                )
            self._tile_cache[key] = size
        return size

    def _read_plane_tiled(
        self,
        reader: IFormatReader,
        meta: CoreMetadata,
        t: int,
        c: int,
        z: int,
        y_start: int,
        x_start: int,
        height: int,
        width: int,
    ) -> np.ndarray:
        """Read large plane via tiling to avoid 2GB Java array limit.

        Key insight: openBytes() dominates time (~98%), so minimize tile count.
        Strategy: Reuse one large buffer, read full-width rows, copy to output.
        """
        n_rgb = meta.shape.rgb
        dtype = meta.dtype

        # Preallocate output
        output_shape = (height, width, n_rgb) if n_rgb > 1 else (height, width)
        output = np.empty(output_shape, dtype=dtype)

        # Calculate tile size
        tile_height = self._calculate_tile_height(meta, width)
        row_bytes = width * dtype.itemsize * n_rgb

        # Allocate buffer with fallback for OOM
        # Key lesson: Heap size often limits us before theoretical 2GB limit
        tile_buffer = None
        # never above tile_height, so the first allocation is always tried
        min_tile_height = min(max(1, height // 100), tile_height)
        OutOfMemoryError = jimport("java.lang.OutOfMemoryError")
        while tile_buffer is None and tile_height >= min_tile_height:
            try:
                tile_buffer = jpype.JArray(jpype.JByte)(tile_height * row_bytes)  # pyright: ignore[reportCallIssue]
            except OutOfMemoryError as e:
                tile_height //= 2
                if tile_height < min_tile_height:
                    gb = tile_height * row_bytes / 1024**3
                    raise MemoryError(
                        f"Cannot allocate {gb:.2f} GB tile buffer. "
                        f"Set JAVA_TOOL_OPTIONS='-Xmx8g' to increase heap. Or further "
                        "reduce tile size by setting the environment variable "
                        "BIOFORMATS_MAX_JAVA_BYTES to a smaller value."
                    ) from e

        plane_idx = reader.getIndex(z, c, t)

        # Read tiles
        y_offset = 0
        for y0 in range(0, height, tile_height):
            h = min(tile_height, height - y0)

            reader.openBytes(plane_idx, tile_buffer, x_start, y_start + y0, width, h)  # pyright: ignore[reportArgumentType]

            # Copy tile data (count is elements, not bytes)
            tile_data = np.frombuffer(
                memoryview(tile_buffer),  # pyright: ignore[reportArgumentType]
                dtype=dtype,
                count=h * width * n_rgb,
            ).copy()

            # Copy to output
            if n_rgb > 1:
                if meta.is_interleaved:
                    output[y_offset : y_offset + h].ravel()[:] = tile_data
                else:
                    # Non-interleaved needs transpose
                    tile = tile_data.reshape(n_rgb, h, width).transpose(1, 2, 0)
                    output[y_offset : y_offset + h] = tile
            else:
                output[y_offset : y_offset + h].ravel()[:] = tile_data

            y_offset += h

        return output

    _service: ClassVar[Any] = None

    @classmethod
    def _create_ome_meta(cls) -> Any:
        """Create an OMEXMLMetadata object to populate."""
        if cls._service is None:
            ServiceFactory = jimport("loci.common.services.ServiceFactory")
            OMEXMLService = jimport("loci.formats.services.OMEXMLService")

            factory = ServiceFactory()
            cls._service = factory.getInstance(OMEXMLService)

        return cls._service.createOMEXMLMetadata()


def _close_java_readers(java_readers: list[IFormatReader]) -> None:
    """Close Java readers if JVM is still running.

    Used as weakref finalizer for last-resort cleanup. This can ONLY close
    the Java file handles - it cannot access Python instance state because
    it's called after the BioFile instance is garbage collected.

    For explicit cleanup, use the BioFile.close() method instead.
    """
    # Only attempt close during normal operation (not shutdown)
    if sys.is_finalizing() or not jpype.isJVMStarted():
        return  # pragma: no cover
    for reader in list(java_readers):
        with suppress(Exception):
            reader.close()


def _configure_reader(
    reader: ImageReader,
    wrappers: Sequence[str],
    *,
    memoize: int,
    options: Mapping[str, Any] | None,
) -> Memoizer | ChannelFiller | ImageReader:
    """Wrap a new ImageReader in `wrappers` (innermost first) and set its options."""
    reader.setFlattenedResolutions(False)
    r: Any = reader
    for name in wrappers:
        if name == "ChannelFiller":
            r = jimport("loci.formats.ChannelFiller")(r)
        elif name == "Memoizer":
            Memoizer = jimport("loci.formats.Memoizer")
            if BIOFORMATS_MEMO_DIR is not None:
                r = Memoizer(r, memoize, BIOFORMATS_MEMO_DIR)
            else:
                r = Memoizer(r, memoize)
        else:  # pragma: no cover
            raise RuntimeError(f"Cannot copy reader wrapper {name!r}")
    if options:
        mo = jimport("loci.formats.in.DynamicMetadataOptions")()
        for name, value in options.items():
            mo.set(name, str(value))
        r.setMetadataOptions(mo)
    return r


def _java_heap_budget() -> int:
    """Bytes that reads may hold in Java arrays: 80% of the free Java heap."""
    rt = jimport("java.lang.Runtime").getRuntime()
    return int((rt.maxMemory() - (rt.totalMemory() - rt.freeMemory())) * 0.8)


def _make_extra_reader(
    main: IFormatReader, path: str, options: Mapping[str, Any] | None
) -> IFormatReader:
    """Create a reader for `path` with the same format and wrappers as `main`.

    Only the main reader's format class is tried, and no metadata store is
    filled, which makes this much cheaper than opening the file from scratch.
    """
    ImageReader = jimport("loci.formats.ImageReader")
    wrappers: list[str] = []
    r: Any = main
    while not isinstance(r, ImageReader):
        wrappers.insert(0, str(r.getClass().getSimpleName()))
        r = r.getReader()
    classes = jimport("loci.formats.ClassList")(jimport("loci.formats.IFormatReader"))
    classes.addClass(cast("Any", r.getReader()).getClass())
    # a huge memo threshold: load an existing memo file, but never write one
    new = _configure_reader(
        ImageReader(classes), wrappers, memoize=2**63 - 1, options=options
    )
    new.setMetadataStore(jimport("loci.formats.meta.DummyMetadata")())
    new.setOriginalMetadataPopulated(False)
    try:
        with quiet_java_log():  # it would repeat what the main reader logged
            new.setId(path)
    except Exception:
        with suppress(Exception):
            new.close()
        raise
    return new


class _EnsureOpenContext(AbstractContextManager[BioFile]):
    """A context manager that ensures BioFile is open and restores state on exit.

    Unlike BioFile.__enter__/__exit__ which destroys on exit, this context manager
    ensures the file is open for the duration of the block, then restores it to
    whatever state it was in before (open or closed).

    Blocks are counted on the BioFile, so overlapping blocks (e.g. from several
    threads) keep the file open until the last one exits.
    """

    def __init__(self, biofile: BioFile) -> None:
        self.biofile = biofile

    def __enter__(self) -> BioFile:
        bf = self.biofile
        with bf._lock:
            if bf.closed:
                bf.open()
                bf._ensure_open_close = True
            bf._ensure_open_count += 1
        return bf

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> Any:
        bf = self.biofile
        with bf._lock:
            bf._ensure_open_count -= 1
            if bf._ensure_open_count == 0 and bf._ensure_open_close:
                bf._ensure_open_close = False
                bf.close()


def _reshape_image_buffer(
    data: np.ndarray,
    *,
    dtype: np.dtype[Any],
    height: int,
    width: int,
    rgb: int,
    interleaved: bool,
) -> np.ndarray:
    """Reshape flat pixel buffer into 2D/3D image array."""
    arr = np.asarray(data, dtype=dtype, copy=False)
    if rgb > 1:
        if interleaved:
            return arr.reshape(height, width, rgb)
        return arr.reshape(rgb, height, width).transpose(1, 2, 0)
    return arr.reshape(height, width)


def _normalize_resolution(resolution: int, resolution_count: int) -> int:
    if resolution < 0:
        resolution += resolution_count
    if not 0 <= resolution < resolution_count:
        raise IndexError(
            f"Resolution {resolution} out of range (0 to {resolution_count - 1})"
        )
    return resolution


def _normalize_thumbnail_max_size(max_size: int | tuple[int, int]) -> tuple[int, int]:
    """Return `(max_width, max_height)` with validation."""
    if isinstance(max_size, int):
        max_size = (max_size, max_size)
    if len(max_size) != 2:  # pragma: no cover
        raise ValueError("max_size must be an int or a tuple of two ints")
    max_width, max_height = max_size
    if max_width < 1 or max_height < 1:  # pragma: no cover
        raise ValueError("max_size values must be >= 1")
    return max_width, max_height


def _thumbnail_target_size(
    width: int, height: int, *, max_size: int | tuple[int, int]
) -> tuple[int, int]:
    """Fit source size inside a box, preserving aspect ratio and never upscaling."""
    max_width, max_height = _normalize_thumbnail_max_size(max_size)
    if width <= max_width and height <= max_height:
        return max(1, width), max(1, height)

    scale = min(max_width / width, max_height / height)
    target_width = max(1, min(max_width, round(width * scale)))
    target_height = max(1, min(max_height, round(height * scale)))
    return target_width, target_height


def _resize_thumbnail(img: np.ndarray, *, target_h: int, target_w: int) -> np.ndarray:
    """Resize image to exact thumbnail shape using pure NumPy.

    Uses area averaging for downscaling and nearest-neighbor for upscaling.
    """
    h, w = img.shape[:2]
    if (h, w) == (target_h, target_w):  # pragma: no cover
        return img

    if target_h >= h or target_w >= w:
        y_idx = np.linspace(0, h - 1, target_h, dtype=np.intp)
        x_idx = np.linspace(0, w - 1, target_w, dtype=np.intp)
        return img[y_idx][:, x_idx]

    y_edges = np.linspace(0, h, target_h + 1)
    x_edges = np.linspace(0, w, target_w + 1)

    y0 = np.floor(y_edges[:-1]).astype(np.intp)
    y1 = np.ceil(y_edges[1:]).astype(np.intp)
    x0 = np.floor(x_edges[:-1]).astype(np.intp)
    x1 = np.ceil(x_edges[1:]).astype(np.intp)

    y1 = np.maximum(y1, y0 + 1)
    x1 = np.maximum(x1, x0 + 1)

    out_shape = (target_h, target_w, *img.shape[2:])
    out = np.empty(out_shape, dtype=np.float64)

    for oy in range(target_h):
        ys, ye = y0[oy], y1[oy]
        for ox in range(target_w):
            xs, xe = x0[ox], x1[ox]
            out[oy, ox] = img[ys:ye, xs:xe].mean(axis=(0, 1))

    if np.issubdtype(img.dtype, np.integer):
        info = np.iinfo(img.dtype)
        out = np.clip(np.rint(out), info.min, info.max)

    return out.astype(img.dtype, copy=False)


def _ver(s: str) -> tuple[int, ...]:
    return tuple(int(x) for x in s.split(".")[:3])
