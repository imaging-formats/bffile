"""Creating the extra Java readers of a `BioFile`."""

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING, Any, cast

from ._java_stuff import metadata_options, quiet_java_log
from ._jimports import jimport
from ._utils import log

if TYPE_CHECKING:
    from collections.abc import Mapping

    from loci.formats import IFormatReader


class ExtraReaderFactory:
    """Creates more readers like `main`, which was just opened.

    Extra readers are copies of `main`, loaded from a snapshot of it in memory,
    because parsing a file can take longer than the reads they speed up.
    Snapshots are made with the serializer that Memoizer uses for memo files,
    but without the OME metadata, which can be large. If copying fails, extra
    readers parse the file.

    Not thread-safe: `ReaderPool` creates one reader at a time.
    """

    def __init__(
        self,
        main: IFormatReader,
        path: str,
        *,
        options: Mapping[str, Any] | None,
        can_copy: bool,
    ) -> None:
        self._path = path
        self._options = options
        self._snapshot: Any = None  # Java byte[]

        # Only the format's own reader is copied, not ImageReader or Memoizer, which
        # just find it or load it.
        self._fill_channels = False
        r: Any = main
        while not isinstance(r, jimport("loci.formats.ImageReader")):
            if isinstance(r, jimport("loci.formats.ChannelFiller")):
                self._fill_channels = True
            r = r.getReader()
        format_reader: Any = r.getReader()
        self._format_class = format_reader.getClass()

        if can_copy:  # now, while no other thread can be using `main`
            try:
                self._snapshot = _serialize(format_reader)
            except Exception as e:
                self._give_up_copying(e)

    def __call__(self) -> IFormatReader:
        if self._snapshot is not None:
            try:
                return self._open(_deserialize(self._snapshot))
            except Exception as e:
                self._give_up_copying(e)
        return self._open(self._new_reader())

    def _new_reader(self) -> Any:
        """Create an unopened reader of the same format, without OME metadata."""
        reader = self._format_class.getDeclaredConstructor().newInstance()
        reader.setFlattenedResolutions(False)
        reader.setMetadataStore(jimport("loci.formats.meta.DummyMetadata")())
        if self._options:
            reader.setMetadataOptions(metadata_options(self._options))
        return reader

    def _open(self, reader: Any) -> IFormatReader:
        """Open the file with a new reader or a copy; close the reader on failure."""
        try:
            with quiet_java_log():  # it would repeat what the main reader logged
                if reader.getCurrentFile() is None:
                    reader.setId(self._path)
                else:  # a copy has parsed the file already
                    reader.reopenFile()
                if self._fill_channels:
                    reader = jimport("loci.formats.ChannelFiller")(reader)
                    reader.setId(self._path)  # doesn't parse the file again
        except BaseException:
            with suppress(Exception):
                reader.close()
            raise
        return reader

    def _give_up_copying(self, error: Exception) -> None:
        """Parse the file for every reader from now on, which is only slower."""
        log.info("Can't copy the reader of %s, parsing instead: %s", self._path, error)
        self._snapshot = None


def _serialize(reader: Any) -> Any:
    output = jimport("com.esotericsoftware.kryo.io.Output")(4096, -1)
    _kryo().writeClassAndObject(output, reader)
    return output.toBytes()


def _deserialize(snapshot: Any) -> Any:
    input_ = jimport("com.esotericsoftware.kryo.io.Input")(snapshot)
    return _kryo().readClassAndObject(input_)


def _kryo() -> Any:
    """Return the serializer of Memoizer, set to leave out OME metadata.

    Metadata stores are written with the fields of DummyMetadata, which has none, so
    a copy gets an empty store.
    """
    kryo = cast("Any", jimport("loci.formats.Memoizer")).KryoDeser().kryo
    FieldSerializer = jimport("com.esotericsoftware.kryo.serializers.FieldSerializer")
    no_fields = FieldSerializer(kryo, jimport("loci.formats.meta.DummyMetadata"))
    kryo.addDefaultSerializer(jimport("loci.formats.meta.MetadataStore"), no_fields)
    return kryo
