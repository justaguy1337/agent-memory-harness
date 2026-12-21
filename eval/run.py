"""Ablation: the same questions answered with different parts of recall switched off.

python -m eval.run [--judge]   writes eval/results.md
It pauses on rate limits and carries on by itself; after a daily limit or any other API failure, rerun it to resume.
"""

import argparse
import hashlib
import json
import re
import shutil
import statistics
import sys
import time
from collections.abc import Callable, Set
from datetime import datetime
from pathlib import Path
from typing import Any

from context import assembler
from harness import llm, loop
from memory import ingest, store
from memory.recall import ALL

ROOT = Path(__file__).parent
REPO = ROOT.parent
CACHE = ROOT / "cache"
PAUSE_S = 60  # after a rate limit that outlasted the retries in harness/llm.py
MAX_PAUSES = 10  # in a row at the same step
RECENT_TURNS = 15  # for last_n_turns: exactly one session
CONFIGS: dict[str, Set[str]] = {
    "last_n_turns": frozenset(),
    "vector_only": frozenset({"semantic"}),
    "hybrid_no_graph": ALL - {"graph", "connected"},
    "full": ALL,
    "full_no_supersession": ALL - {"supersession", "connected"},
    "full_no_connected": ALL - {"connected"},
}
CATEGORIES = ("current_state", "historical", "multi_hop", "multi_hop_hard", "temporal_window")
JUDGE_PROMPT = (
    "You grade answers. Reply YES if the answer gives the correct fact as its conclusion, NO if it is wrong, says it "
    "does not know, or leaves open which of several facts is right. Extra correct detail is fine. Reply YES or NO only."
)


class ApiFailure(Exception):
    """A provider call failed. Not a wrong answer: stop, and resume later."""

    def __init__(self, where: str, error: str) -> None:
        super().__init__(f"{where}: {error}")
        self.where = where
        # Google names its daily quota in the error; a pause of a minute can't help there
        self.rate_limited = re.match(r"(\w+: )?429\b", error) is not None and "PerDay" not in error


def resuming[T](work: Callable[[], T]) -> T:
    """Run work, which caches its progress, and run it again after a pause whenever it hits a rate limit."""
    where, pauses = None, 0
    while True:
        try:
            return work()
        except ApiFailure as e:
            if e.where != where:
                where, pauses = e.where, 0
            if not e.rate_limited or pauses == MAX_PAUSES:
                raise
            pauses += 1
            print(f"rate limited at {where}, resuming in {PAUSE_S} s ({pauses}/{MAX_PAUSES})", flush=True)
            time.sleep(PAUSE_S)


def evaluate(users: dict[str, dict], questions: list[dict]) -> list[dict]:
    """One record per question and config. Finished answers are cached, so a stopped run resumes."""
    databases = {q["user"]: None for q in questions}
    for name in databases:
        databases[name] = ingest_user(users[name])
    code = [*REPO.glob("harness/*.py"), *REPO.glob("context/*.py"), *REPO.glob("memory/*.py"), Path(__file__)]
    answers = CACHE / f"answers-{_fingerprint(users, questions, files=code)}.jsonl"
    records = [json.loads(line) for line in answers.read_text("utf-8").splitlines()] if answers.exists() else []
    done = {(r["question_id"], r["config"]) for r in records}
    # configs alternate within a question, so API slowdowns hit all of them alike
    for question in questions:
        for config in CONFIGS:
            if (question["id"], config) in done:
                continue
            record = _ask(question, config, users[question["user"]], databases[question["user"]])
            with answers.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            records.append(record)
            mark = "ok   " if is_correct(record["answer"], question["gold_keywords"]) else "WRONG"
            print(f"{question['id']:18} {config:21} {mark} {record['latency_ms']:6} ms", flush=True)
    return records


def ingest_user(user: dict) -> Path:
    """Replay a user's messages through the real `ingest`, once; all configs share the resulting database."""
    code = [REPO / "memory" / f"{name}.py" for name in ("extract", "ingest", "resolve", "store")]
    path = CACHE / f"{user['user']}-{_fingerprint(user, files=code)}.db"
    progress = path.with_suffix(".progress")
    path.parent.mkdir(parents=True, exist_ok=True)
    store.DB_PATH = path
    store.connect().close()
    done = int(progress.read_text()) if progress.exists() else 0
    messages = [(s["now"], m) for s in user["sessions"] for m in s["messages"]]
    for number, (now, message) in enumerate(messages[done:], done + 1):
        try:
            turns = [{"role": "user", "content": message}]
            ingest.ingest(turns, datetime.fromisoformat(now), session_id=f"eval-ingest-{path.stem}", step=number)
        except Exception as e:
            raise ApiFailure(f"ingesting {user['user']} message {number}", f"{type(e).__name__}: {e}") from e
        progress.write_text(str(number))
        print(f"ingested {user['user']} {number}/{len(messages)}", flush=True)
    return path


def _ask(question: dict, config: str, user: dict, database: Path) -> dict:
    session_id = f"eval-{config}-{question['id']}"
    state_file, trace_file = Path(f"state/{session_id}.json"), Path(f"traces/{session_id}.jsonl")
    for leftover in (state_file, trace_file):
        leftover.unlink(missing_ok=True)
    if config == "last_n_turns":
        _write_recent_turns(session_id, user, state_file)
    # recall counts hits, so every question gets its own copy
    store.DB_PATH = CACHE / "question.db"
    shutil.copyfile(database, store.DB_PATH)

    start = time.perf_counter()
    asked_at = datetime.fromisoformat(question["ask_at"])
    state = loop.run(question["question"], session_id, now=asked_at, use=CONFIGS[config], remember=False)
    elapsed_ms = (time.perf_counter() - start) * 1000

    # a fake or crashed call may leave no span, so the state's own error counts too
    spans = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    broken = [s["error"] for s in spans if s["error"] and s["span"] in ("llm_call", "recall", "compact")]
    if broken or (state.error and not state.error.startswith(("reached max_steps", "tool call still invalid"))):
        raise ApiFailure(session_id, (broken or [state.error])[0])
    return {
        "question_id": question["id"],
        "config": config,
        "answer": state.answer or "",
        "tokens_in": sum(s["tokens_in"] for s in spans if s["span"] == "llm_call" and s["data"].get("op") == "chat"),
        "latency_ms": round(elapsed_ms - sum(s["data"].get("waited_ms", 0) for s in spans if s["span"] == "llm_call")),
        "recalled": next((s["data"] for s in spans if s["span"] == "recall"), []),
    }


def _write_recent_turns(session_id: str, user: dict, state_file: Path) -> None:
    recent = [m for s in user["sessions"] for m in s["messages"]][-RECENT_TURNS:]
    messages = [m for text in recent for m in (_user(text), llm.LLMResponse(text="Okay.").as_message())]
    state = loop.State(session_id=session_id, task=recent[-1], status="done", messages=messages)
    state_file.parent.mkdir(exist_ok=True)
    state_file.write_text(state.model_dump_json(), encoding="utf-8")


def _user(text: str) -> dict[str, str]:
    return {"role": "user", "content": text}


def is_correct(answer: str, gold_keywords: list[str]) -> bool:
    return any(keyword.lower() in answer.lower() for keyword in gold_keywords)


def judge(records: list[dict], questions: list[dict]) -> None:
    """Adds record["judge"]. Verdicts are cached by question, reference and answer."""
    path = CACHE / f"judge-{_fingerprint(JUDGE_PROMPT)}.json"
    verdicts = json.loads(path.read_text("utf-8")) if path.exists() else {}
    by_id = {q["id"]: q for q in questions}
    for record in records:
        q = by_id[record["question_id"]]
        text = f"Question: {q['question']}\nCorrect fact: {q['gold_answer']}\nAnswer to grade: {record['answer']}"
        if text not in verdicts:
            messages = [{"role": "system", "content": JUDGE_PROMPT}, _user(text)]
            try:
                reply = llm.chat(messages, session_id="eval-judge").text
            except Exception as e:
                raise ApiFailure(f"judging {q['id']} {record['config']}", f"{type(e).__name__}: {e}") from e
            verdicts[text] = reply.strip().upper().startswith("YES")
            path.write_text(json.dumps(verdicts, indent=1), encoding="utf-8")
        record["judge"] = verdicts[text]


def report(records: list[dict], questions: list[dict]) -> str:
    by_id = {q["id"]: q for q in questions}
    judged = all("judge" in r for r in records)
    header = ["config", *CATEGORIES, "overall", *(["judge overall"] if judged else []), "mean tokens_in", "p50 latency"]
    lines = [
        "# Ablation results",
        "",
        f"Chat: `{llm.CHAT_MODEL}`, embeddings: `{llm.EMBED_MODEL}`, {len(questions)} questions, one run. "
        f"Context budget {assembler.BUDGETS['total']} tokens.",
        "",
        "|" + "|".join(f" {h} " for h in header) + "|",
        "|" + "---|" * len(header),
    ]
    for config in CONFIGS:
        mine = [r for r in records if r["config"] == config]
        right = {r["question_id"]: is_correct(r["answer"], by_id[r["question_id"]]["gold_keywords"]) for r in mine}
        cells = [_percent([ok for id, ok in right.items() if by_id[id]["category"] == c]) for c in CATEGORIES]
        cells.append(_percent(list(right.values())))
        if judged:
            cells.append(_percent([r["judge"] for r in mine]))
        cells.append(f"{statistics.mean(r['tokens_in'] for r in mine):.0f}")
        cells.append(f"{statistics.median(r['latency_ms'] for r in mine) / 1000:.1f} s")
        lines.append(f"| `{config}` | " + " | ".join(cells) + " |")
    lines += [
        "",
        "- Category columns and `overall`: the answer contains any gold keyword."
        + (" `judge overall`: an LLM compares the answer with the reference." if judged else ""),
        f"- `last_n_turns`: the last {RECENT_TURNS} turns (one session) and no memory. "
        "All other configs: a new session with recalled memories only.",
        "- `p50 latency` leaves out waits for pacing and retries.",
        "- All configs share one ingestion per user. Every question starts from a fresh copy of that database.",
        f"- Small sample: {len(questions)} questions, so one answer moves a category by a lot. Treat gaps as hints.",
        "",
        "## Example failures of `full`",
    ]
    failures = [
        r
        for r in records
        if r["config"] == "full" and not is_correct(r["answer"], by_id[r["question_id"]]["gold_keywords"])
    ]
    for r in failures[:3]:
        q = by_id[r["question_id"]]
        lines += ["", f"### {q['id']} ({q['user']}): {q['question']}", "", f"Expected: {q['gold_answer']}. Got:", ""]
        lines += ["> " + " ".join(r["answer"].split()), "", "```"]
        for m in r["recalled"]:
            signals = " ".join(f"{name}#{rank}" for name, rank in m["signals"].items())
            lines.append(f"{m['score']:.4f}  {signals:<45}  {m['content']}")
        lines.append("```")
    if not failures:
        lines += ["", "None in this run."]
    return "\n".join(lines) + "\n"


def _percent(results: list[bool]) -> str:
    return f"{100 * sum(results) / len(results):.0f}%" if results else "–"


def _fingerprint(*data: Any, files: list[Path] = []) -> str:
    """Changes with the data, the models or the code, so a stale cache is never reused."""
    digest = hashlib.sha256(json.dumps([data, llm.CHAT_MODEL, llm.EMBED_MODEL], sort_keys=True).encode())
    for file in sorted(files):
        digest.update(file.read_bytes())
    return digest.hexdigest()[:10]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", action="store_true", help="add an LLM judge as a second score")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    users = {p.stem: json.loads(p.read_text("utf-8")) for p in sorted((ROOT / "data/users").glob("*.json"))}
    questions = json.loads((ROOT / "data/questions.json").read_text("utf-8"))
    try:
        records = resuming(lambda: evaluate(users, questions))
        if args.judge:
            resuming(lambda: judge(records, questions))
    except ApiFailure as e:
        sys.exit(f"stopped: {e}\nFinished work is saved. Run the same command again to resume.")
    text = report(records, questions)
    (ROOT / "results.md").write_text(text, encoding="utf-8")
    print(f"\n{text}")


if __name__ == "__main__":
    main()
