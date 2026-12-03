"""Every Java class name bffile passes to jimport must exist in the JVM."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import bffile
from bffile._jimports import jimport


def _jimport_classnames() -> list[str]:
    """Class names in jimport's Literal overloads and jimport("...") calls.

    The typing stubs rename Java packages that are Python keywords (`in_`,
    `print_`); only the Java spelling resolves at runtime, so a stub spelling
    here fails the test.
    """
    names: set[str] = set()
    for path in Path(bffile.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.FunctionDef) and node.name == "jimport":
                arg = node.args.args[0].annotation
                if isinstance(arg, ast.Subscript):  # Literal["..."]
                    arg = arg.slice
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "jimport"
                and node.args
            ):
                arg = node.args[0]
            else:
                continue
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                names.add(arg.value)
    return sorted(names)


@pytest.mark.parametrize("classname", _jimport_classnames())
def test_jimport_classname_exists(classname: str) -> None:
    jimport(classname)
