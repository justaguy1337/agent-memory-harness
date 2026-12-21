import ast
import contextvars
import operator
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from harness.llm import ToolCall
from harness.scope import ROOT
from obs import trace


class Tool(BaseModel):
    name: str
    description: str
    args: type[BaseModel]
    fn: Callable[[Any], str]
    timeout_s: float = 5.0


class ToolResult(BaseModel):
    content: dict[str, Any]
    status: Literal["ok", "error", "invalid"]  # invalid = the model must repair the call


REGISTRY: dict[str, Tool] = {}


def execute(call: ToolCall, session_id: str, step: int) -> ToolResult:
    """Run one tool call. Every failure comes back as a result; nothing is raised."""
    start = time.perf_counter()
    result = _execute(call)
    trace.emit(
        session_id,
        "tool_call",
        step,
        latency_ms=round((time.perf_counter() - start) * 1000),
        error=result.content.get("error"),
        data={"tool": call.name, "args": call.args, "invalid": result.status == "invalid"},
    )
    return result


def _execute(call: ToolCall) -> ToolResult:
    tool = REGISTRY.get(call.name)
    if tool is None:
        schemas = {t.name: t.args.model_json_schema() for t in REGISTRY.values()}
        return _invalid(f"unknown tool {call.name!r}", schemas)
    try:
        args = tool.args.model_validate(call.args)
    except ValidationError as e:
        return _invalid(f"invalid arguments: {e}", tool.args.model_json_schema())

    outcome: list[ToolResult] = []

    def target() -> None:
        try:
            outcome.append(ToolResult(content={"result": tool.fn(args)}, status="ok"))
        except Exception as e:
            outcome.append(ToolResult(content={"error": f"{type(e).__name__}: {e}"}, status="error"))

    # shortcut: a timed-out thread keeps running in the background, use a subprocess once tools have side effects
    thread = threading.Thread(target=contextvars.copy_context().run, args=(target,), daemon=True)
    thread.start()
    thread.join(tool.timeout_s)
    if not outcome:
        return ToolResult(content={"error": f"{tool.name} timed out after {tool.timeout_s}s"}, status="error")
    return outcome[0]


def _invalid(error: str, schema: dict[str, Any]) -> ToolResult:
    return ToolResult(content={"error": error, "expected_schema": schema}, status="invalid")


class CalculatorArgs(BaseModel):
    expression: str = Field(description="Arithmetic only, e.g. '(2 + 3) * 4'. Operators: + - * / // % **")


class ReadFileArgs(BaseModel):
    path: str = Field(description="Path relative to the workspace directory, e.g. 'data.txt'")


class SearchNotesArgs(BaseModel):
    query: str = Field(min_length=1, description="Case-insensitive substring to look for")


def _pow(base: float, exponent: float) -> float:
    # a huge int power holds the GIL, so the tool timeout could never interrupt it
    if isinstance(base, int) and isinstance(exponent, int) and base.bit_length() * abs(exponent) > 10_000:
        raise ValueError("power too large")
    return base**exponent


OPERATORS: dict[type[ast.AST], Callable[..., float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: _pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _evaluate(node: ast.AST) -> float:
    match node:
        case ast.Constant(value=int() | float() as value):
            return value
        case ast.BinOp(left=left, op=op, right=right) if type(op) in OPERATORS:
            return OPERATORS[type(op)](_evaluate(left), _evaluate(right))
        case ast.UnaryOp(op=op, operand=operand) if type(op) in OPERATORS:
            return OPERATORS[type(op)](_evaluate(operand))
    raise ValueError(f"unsupported expression: {ast.unparse(node)}")


def calculator(args: CalculatorArgs) -> str:
    return str(_evaluate(ast.parse(args.expression.strip(), mode="eval").body))


def read_file(args: ReadFileArgs) -> str:
    root = (ROOT.get() / "workspace").resolve()
    path = Path(args.path)
    if path.parts[:1] == ("workspace",):  # models often repeat the directory name
        path = path.relative_to("workspace")
    target = (root / path).resolve()
    if not target.is_relative_to(root):
        raise PermissionError("path is outside the workspace")
    return target.read_text(encoding="utf-8")


def search_notes(args: SearchNotesArgs) -> str:
    hits = [
        f"{path.name}:{number}: {line}"
        for path in sorted((ROOT.get() / "notes").glob("*.md"))
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if args.query.lower() in line.lower()
    ]
    return "\n".join(hits) or "no matches"


for _tool in (
    Tool(name="calculator", description="Evaluate an arithmetic expression.", args=CalculatorArgs, fn=calculator),
    Tool(name="read_file", description="Read a text file from the workspace.", args=ReadFileArgs, fn=read_file),
    Tool(name="search_notes", description="Search the user's markdown notes.", args=SearchNotesArgs, fn=search_notes),
):
    REGISTRY[_tool.name] = _tool
