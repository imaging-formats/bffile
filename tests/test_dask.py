"""Test dask integration."""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from bffile import BioFile

if TYPE_CHECKING:
    from pathlib import Path


def test_to_dask_returns_array(simple_file: Path) -> None:
    pytest.importorskip("dask")
    with BioFile(simple_file) as bf:
        darr = bf.to_dask()
        assert hasattr(darr, "compute")
        assert hasattr(darr, "shape")
        assert hasattr(darr, "dtype")


def test_to_dask_custom_chunks(simple_file: Path) -> None:
    pytest.importorskip("dask")
    with BioFile(simple_file) as bf:
        darr = bf.to_dask(chunks=(1, 1, 1, -1, -1))
        assert darr.chunks is not None


def test_to_dask_compute(simple_file: Path) -> None:
    dask = pytest.importorskip("dask")
    with BioFile(simple_file) as bf:
        darr = bf.to_dask()
        with dask.config.set(scheduler="synchronous"):
            result = darr.compute()
        assert result.shape == darr.shape


def test_to_dask_import_error(
    simple_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "dask.array", None)
    with BioFile(simple_file) as bf:
        with pytest.raises(ImportError, match="Dask is required"):
            bf.to_dask()


def test_to_dask_with_tiles(simple_file: Path) -> None:
    """Test tile-based chunking with explicit tile size."""
    pytest.importorskip("dask")
    with BioFile(simple_file) as bf:
        darr = bf.to_dask(tile_size=(16, 16))
        assert darr.chunks is not None


def test_to_dask_tiles_auto(data_dir: Path) -> None:
    """tile_size="auto" chunks Y and X by BioFile._auto_tile_size()."""
    pytest.importorskip("dask")
    with BioFile(data_dir / "CMU-1-Small-Region.svs") as bf:
        darr = bf.to_dask(tile_size="auto")
        assert (darr.chunks[3][0], darr.chunks[4][0]) == bf._auto_tile_size(0, 0)
        np.testing.assert_array_equal(darr.compute(), np.asarray(bf.as_array()))


def test_to_dask_tile_size_chunks_mutually_exclusive(simple_file: Path) -> None:
    """Test that tile_size and chunks cannot be used together."""
    pytest.importorskip("dask")
    with BioFile(simple_file) as bf:
        with pytest.raises(ValueError, match="mutually exclusive"):
            bf.to_dask(chunks=(1, 1, 1, -1, -1), tile_size=(512, 512))


def test_to_dask_tile_size_validation(simple_file: Path) -> None:
    """Test that tile_size is validated."""
    pytest.importorskip("dask")
    with BioFile(simple_file) as bf:
        with pytest.raises(ValueError, match="tile_size must be"):
            bf.to_dask(tile_size=(512,))  # type: ignore[arg-type]


def test_dask_stack_series(multiseries_file: Path) -> None:
    """da.stack indexes each chunk with a newaxis (#66)."""
    da = pytest.importorskip("dask.array")
    with BioFile(multiseries_file) as bf:
        stacked = da.stack([s.to_dask() for s in bf])
        expected = np.stack([np.asarray(s.as_array()) for s in bf])
        np.testing.assert_array_equal(stacked[1:3, 2, 1].compute(), expected[1:3, 2, 1])


def test_dask_chunks_are_numpy(simple_file: Path) -> None:
    """Chunks must be ndarrays, not LazyBioArray views, for numpy ops to work."""
    pytest.importorskip("dask")
    with BioFile(simple_file) as bf:
        darr = bf.to_dask()
        result = (darr + 1).compute()
        assert isinstance(result, np.ndarray)
        np.testing.assert_array_equal(result, np.asarray(bf.as_array()) + 1)
        assert darr.astype("float32").compute().dtype == np.float32


def test_dask_slice_reads_only_region(
    simple_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Slicing the dask array reads just the requested region, not whole chunks."""
    da = pytest.importorskip("dask.array")
    if getattr(da, "ARRAY_EXPR_ENABLED", False):
        pytest.skip("array-expr does not fuse slices into from_array reads")
    with BioFile(simple_file) as bf:
        darr = bf.to_dask()
        read_shapes = []
        orig_read = BioFile._read_plane

        def _spy(self: BioFile, *args: Any) -> np.ndarray:
            read_shapes.append((plane := orig_read(self, *args)).shape)
            return plane

        monkeypatch.setattr(BioFile, "_read_plane", _spy)
        assert darr[0, 0, 0, :4, :4].compute().shape == (4, 4)
        assert read_shapes == [(4, 4)]


def test_dask_threaded_compute_while_closed(multiseries_file: Path) -> None:
    """Parallel chunk reads of a closed file must not close it under each other."""
    dask = pytest.importorskip("dask")
    with BioFile(multiseries_file) as bf:
        darr = bf.to_dask(chunks=(1, 1, 1, -1, -1))
        expected = np.asarray(bf.as_array())
        bf.close()  # e.g. bioio closes the file between computes
        with dask.config.set(scheduler="threads"):
            for _ in range(5):  # the race is intermittent without the fix
                np.testing.assert_array_equal(darr.compute(), expected)


def test_dask_array_is_picklable(simple_file: Path) -> None:
    """Dask arrays from to_dask() must be picklable (needed by distributed)."""
    dask = pytest.importorskip("dask")
    with BioFile(simple_file) as bf:
        darr = bf.to_dask()
        roundtripped = pickle.loads(pickle.dumps(darr))
        with dask.config.set(scheduler="synchronous"):
            assert roundtripped.compute().shape == darr.shape


def test_dask_to_zarr(simple_file: Path, tmp_path: Path) -> None:
    """Dask arrays can be written to zarr (issue #61)."""
    da = pytest.importorskip("dask.array")
    zarr = pytest.importorskip("zarr")
    with BioFile(simple_file) as bf:
        darr = bf.to_dask()
        zarr_path = tmp_path / "test.zarr"
        da.to_zarr(darr, str(zarr_path))
        stored = zarr.open_array(zarr_path, mode="r")
        assert stored.shape == darr.shape
