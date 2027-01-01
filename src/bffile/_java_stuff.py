from __future__ import annotations

import contextlib
import logging
import os
import threading
import warnings
from datetime import UTC, datetime
from functools import cache
from typing import TYPE_CHECKING, Any

import jpype
import scyjava
import scyjava.config
from jpype.types import JString

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

MAVEN_COORDINATE = "org.openmicroscopy:formats-gpl:RELEASE"


def _parse_bioformats_version(value: str) -> str | None:
    """Return the Maven coordinate for a `BIOFORMATS_VERSION` value.

    Full coordinates are returned unchanged. Bare release versions get the group they
    were published under: Bio-Formats moved from `ome` to `org.openmicroscopy` in 9.0.
    Returns None if the value is neither.
    """
    if ":" not in value and all(x.isdigit() for x in value.split(".")):
        group = "org.openmicroscopy" if int(value.split(".")[0]) >= 9 else "ome"
        return f"{group}:formats-gpl:{value}"
    return value if 2 <= len(value.split(":")) <= 5 else None


# Configure Java constraints from environment variables
# BFF_JAVA_VENDOR: Java vendor (e.g., "zulu-jre", "adoptium", "temurin")
# BFF_JAVA_VERSION: Java version (e.g., "11", "17", "21")
# BFF_JAVA_FETCH: Fetch mode ("always", "never", "auto", default is "always")
_bff_vendor = os.getenv("BFF_JAVA_VENDOR") or None
_bff_version = os.getenv("BFF_JAVA_VERSION") or None
_bff_fetch = os.getenv("BFF_JAVA_FETCH") or None
_kwargs: dict[str, str] = {}
if _bff_vendor:
    _kwargs["vendor"] = _bff_vendor
if _bff_version:
    _kwargs["version"] = _bff_version
elif scyjava.config.get_java_version() == "11":
    # Prefer Java 21 (faster with Bio-Formats), but only when scyjava's default
    # is untouched: scyjava.config is shared by everything in the process.
    _kwargs["version"] = "21"
if _bff_fetch:
    _kwargs["fetch"] = _bff_fetch
if _kwargs:
    scyjava.config.set_java_constraints(**_kwargs)

# Check if the BIOFORMATS_VERSION environment variable is set
# and if so, use it as the Maven coordinate
if _bf_version := os.getenv("BIOFORMATS_VERSION", ""):
    if (coord := _parse_bioformats_version(_bf_version)) is None:
        warnings.warn(
            f"Invalid BIOFORMATS_VERSION env var: {_bf_version!r}. "
            "Must be a release version (e.g. 8.5.0) or a maven coordinate with "
            "2-5 elements. "
            f"Using default {MAVEN_COORDINATE!r}",
            stacklevel=2,
        )
    else:
        MAVEN_COORDINATE = coord
        # older Bio-Formats releases depend on artifacts (e.g. woolz:JWlz) that
        # are only hosted on the OME artifactory
        scyjava.config.add_repositories(
            {"ome": "https://artifacts.openmicroscopy.org/artifactory/repo"}
        )

scyjava.config.endpoints.append(MAVEN_COORDINATE)
# NB: logback 1.3.x is the last version with Java 8 support!
scyjava.config.endpoints.append("ch.qos.logback:logback-classic:1.3.15")

# #################################### LOGGING ####################################

# python-side logger

LOGGER = logging.getLogger("bffile")
fmt = (
    "%(asctime)s.%(msecs)03d "  # timestamp with milliseconds
    "[%(levelname)-5s] "  # level, padded
    "%(name)s:%(lineno)d - "  # logger name and line no.
    "%(message)s"  # the log message
)
datefmt = "%Y-%m-%d %H:%M:%S"
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter(fmt=fmt, datefmt=datefmt))
# avoid double-logs if somebody has already attached handlers
if not any(isinstance(h, logging.StreamHandler) for h in LOGGER.handlers):
    LOGGER.addHandler(handler)


# logback level names -> Python logging levels
_JAVA_TO_PY_LEVEL = {
    "TRACE": logging.DEBUG,
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARN": logging.WARNING,
    "ERROR": logging.ERROR,
}


# set while this thread's Java log events below ERROR should be dropped
_QUIET = threading.local()


@contextlib.contextmanager
def quiet_java_log() -> Iterator[None]:
    """Drop Java log events below ERROR that this thread emits in the block."""
    prev = getattr(_QUIET, "active", False)
    _QUIET.active = True
    try:
        yield
    finally:
        _QUIET.active = prev


def _java_root_logger() -> Any:
    """Return the Java root logger (a logback Logger, unless another SLF4J
    binding is on the classpath)."""
    Slf4jFactory = scyjava.jimport("org.slf4j.LoggerFactory")
    return Slf4jFactory.getILoggerFactory().getLogger("ROOT")


def redirect_java_logging(logger: logging.Logger | None = None) -> None:
    """Redirect Java logging to Python logger."""
    _logger = logger or LOGGER

    class PyAppender:
        def doAppend(self, event: Any) -> None:
            # event is an ILoggingEvent
            msg = str(event.getFormattedMessage())
            level = _JAVA_TO_PY_LEVEL.get(str(event.getLevel()), logging.INFO)
            # logback appends on the thread that logged, so this is that thread's
            if level < logging.ERROR and getattr(_QUIET, "active", False):
                return
            # dispatch to Python logger
            _logger.log(level, msg)

        def getName(self) -> str:
            return "PyAppender"

    # Create a proxy for the Appender interface
    proxy = jpype.JProxy("ch.qos.logback.core.Appender", inst=PyAppender())

    root = _java_root_logger()

    # remove the console appender
    with contextlib.suppress(AttributeError):
        for appender in root.iteratorForAppenders():
            if appender.getName() in ("console", "PyAppender"):
                root.detachAppender(appender)

        # add the Python appender
        root.addAppender(proxy)

    sync_java_log_level()


def sync_java_log_level() -> None:
    """Set the Java root log level from the "bffile" logger's effective level.

    Each Java event that reaches Python crosses JPype and takes the GIL, and some
    readers log thousands of DEBUG events per read. Runs at JVM start and on
    every `BioFile.open()`, so a Python level change applies from the next open.
    """
    if not jpype.isJVMStarted():
        return  # start_jvm() syncs once the JVM is up
    py_level = LOGGER.getEffectiveLevel()
    # lowest Java level that Python keeps; TRACE stays off, as in logback's default
    java_level = next(
        (
            name
            for name in ("DEBUG", "INFO", "WARN", "ERROR")
            if _JAVA_TO_PY_LEVEL[name] >= py_level
        ),
        "OFF",
    )
    Level = scyjava.jimport("ch.qos.logback.classic.Level")
    with contextlib.suppress(AttributeError):  # not a logback logger
        _java_root_logger().setLevel(Level.toLevel(java_level))


@cache  # run only once
def start_jvm() -> None:
    """Start the JVM if not already running."""
    scyjava.start_jvm()  # won't repeat if already running
    redirect_java_logging()


def metadata_options(options: Mapping[str, Any]) -> Any:
    """Convert reader options to Java."""
    mo = scyjava.jimport("loci.formats.in.DynamicMetadataOptions")()
    for name, value in options.items():
        mo.set(name, str(value))
    return mo


def jtype_to_python(obj: Any) -> Any:
    """Convert a Java type to a native Python type if possible."""
    if isinstance(obj, JString):
        return str(obj)
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return float(obj)
    if isinstance(obj, bool):
        return bool(obj)
    if hasattr(obj, "to_pint"):
        return obj.to_pint()
    if hasattr(obj, "asInstant"):
        # ome.xml.model.primitives.Timestamp -> datetime
        return datetime.fromisoformat(str(obj.getValue())).replace(tzinfo=UTC)
    if isinstance(obj, jpype.JClass("java.util.Map")):
        return {jtype_to_python(k): jtype_to_python(v) for k, v in obj.items()}
    if isinstance(obj, jpype.JClass("java.util.Collection")):
        return [jtype_to_python(item) for item in obj]
    # Fallback: convert any remaining Java object to string
    if hasattr(obj, "toString"):
        return str(obj)
    return obj
