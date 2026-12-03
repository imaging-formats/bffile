"""Java (logback) log events must reach Python at their own level."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pytest

from bffile import BioFile
from bffile._java_stuff import _java_root_logger, start_jvm, sync_java_log_level
from bffile._jimports import jimport

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture(autouse=True)
def _resync_java_level() -> Iterator[None]:
    start_jvm()  # otherwise sync_java_log_level() is a no-op
    yield
    # the Java level is global: don't leak a test's level into later tests
    sync_java_log_level()  # caplog has already put the Python level back


def _java_root_level() -> str:
    return str(_java_root_logger().getLevel())


@pytest.mark.parametrize(
    ("method", "level"),
    [
        ("debug", logging.DEBUG),
        ("info", logging.INFO),
        ("warn", logging.WARNING),
        ("error", logging.ERROR),
    ],
)
def test_java_log_level(
    method: str, level: int, caplog: pytest.LogCaptureFixture
) -> None:
    java_logger = jimport("org.slf4j.LoggerFactory").getLogger("bffile.test")
    msg = f"java {method} message"
    with caplog.at_level(logging.DEBUG, logger="bffile"):
        sync_java_log_level()
        getattr(java_logger, method)(msg)
    assert [(r.levelno, r.message) for r in caplog.records if r.message == msg] == [
        (level, msg)
    ]


def test_java_warning_visible_at_default_level(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Python's default level is WARNING: Java warnings must not be dropped
    java_logger = jimport("org.slf4j.LoggerFactory").getLogger("bffile.test")
    with caplog.at_level(logging.WARNING, logger="bffile"):
        sync_java_log_level()
        java_logger.debug("java debug noise")
        java_logger.warn("java warning")
    assert [r.message for r in caplog.records] == ["java warning"]


@pytest.mark.parametrize(
    ("py_level", "java_level"),
    [
        (logging.DEBUG, "DEBUG"),
        (15, "INFO"),
        (logging.INFO, "INFO"),
        (logging.WARNING, "WARN"),
        (logging.ERROR, "ERROR"),
        (logging.CRITICAL, "OFF"),
    ],
)
def test_java_drops_what_python_drops(
    py_level: int, java_level: str, caplog: pytest.LogCaptureFixture
) -> None:
    # every Java event that reaches Python takes the GIL, so filter in Java
    with caplog.at_level(py_level, logger="bffile"):
        sync_java_log_level()
        assert _java_root_level() == java_level


def test_open_picks_up_python_level(
    simple_file: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="bffile"):
        BioFile(simple_file).open().destroy()
        assert _java_root_level() == "WARN"
    with caplog.at_level(logging.INFO, logger="bffile"):
        BioFile(simple_file).open().destroy()
        assert _java_root_level() == "INFO"
