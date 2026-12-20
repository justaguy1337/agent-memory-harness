from pathlib import Path

import pytest

from harness import tools
from harness.llm import ToolCall


def result(name: str, **args) -> dict:
    return tools.execute(ToolCall(name=name, args=args), "s", 1).content


@pytest.mark.parametrize("path", ["../secret.txt", "sub/../../secret.txt", "../workspace2/secret.txt"])
def test_read_file_rejects_escapes(path):
    Path("workspace").mkdir()
    Path("workspace2").mkdir()
    Path("secret.txt").write_text("secret")
    Path("workspace2/secret.txt").write_text("secret")
    assert "outside" in result("read_file", path=path)["error"]
    assert "outside" in result("read_file", path=str(Path("secret.txt").resolve()))["error"]


def test_read_file_reads_workspace():
    Path("workspace").mkdir()
    Path("workspace/a.txt").write_text("héllo", encoding="utf-8")
    assert result("read_file", path="a.txt") == {"result": "héllo"}
    assert result("read_file", path="workspace/a.txt") == {"result": "héllo"}


def test_calculator():
    assert result("calculator", expression="-(2 + 3) * 4 / 2 ** 2") == {"result": "-5.0"}


@pytest.mark.parametrize("expression", ["__import__('os')", "9**9**9", "'a'*3"])
def test_calculator_rejects_unsafe_input(expression):
    assert "error" in result("calculator", expression=expression)


def test_search_notes_is_case_insensitive():
    Path("notes").mkdir()
    Path("notes/a.md").write_text("one\nAppend-Only store\n")
    assert result("search_notes", query="append-only") == {"result": "a.md:2: Append-Only store"}
    assert result("search_notes", query="zzz") == {"result": "no matches"}
