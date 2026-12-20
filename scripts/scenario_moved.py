"""Three dated sessions through the real harness: facts, a change, then questions about both."""

import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from harness.loop import run
from memory import store

FACTS = [
    (datetime(2024, 6, 10, tzinfo=timezone.utc), ["I live in Pune and work at Acme.", "Acme uses Kafka."]),
    (datetime(2025, 4, 5, tzinfo=timezone.utc), ["I moved to Bangalore in March 2025 and joined Globex."]),
]
ASKED_AT = datetime(2025, 6, 1, tzinfo=timezone.utc)
QUESTIONS = [  # (question, any of these words makes the answer right)
    ("Where do I live?", ["Bangalore"]),
    ("Where did I live before?", ["Pune"]),
    ("What does my old company use?", ["Kafka"]),
    ("What happened in March 2025?", ["Bangalore", "Globex"]),
]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    store.DB_PATH = Path("data/scenario_moved.db")  # its own database, recreated on every run
    store.DB_PATH.unlink(missing_ok=True)
    name = f"moved-{datetime.now():%Y%m%d-%H%M%S}"
    for number, (now, messages) in enumerate(FACTS, 1):
        for message in messages:
            print(f"[{now.date()}] {message}")
            run(message, f"{name}-{number}", now=now)
    correct = 0
    for question, words in QUESTIONS:
        state = run(question, f"{name}-3", now=ASKED_AT)
        answer = state.answer or f"FAILED: {state.error}"
        right = any(word in answer for word in words)
        correct += right
        print(f"\n[{ASKED_AT.date()}] {question}\n  {'ok   ' if right else 'WRONG'} {' '.join(answer.split())}")
    print(f"\n{correct}/{len(QUESTIONS)} correct. trace: python -m obs.view {name}-3")


if __name__ == "__main__":
    main()
