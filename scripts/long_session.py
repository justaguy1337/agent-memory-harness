"""Replay 150 synthetic turns through the context assembler with a 2000-token budget.

User and assistant turns are canned; only compaction calls the real LLM.
"""

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from context import assembler
from harness.llm import LLMResponse
from harness.loop import State

TURNS = 150
FACTS = {
    1: "Hi, I'm Priya and I live in Bangalore.",
    2: "I'm severely allergic to peanuts, please remember that.",
    3: "My project is codenamed Bluefin and it ships on 14 March.",
    60: "Update: the Bluefin ship date moved to 2 April.",
    100: "I adopted a cat called Miso.",
}
TOPICS = ["sorting algorithms", "houseplants", "train travel", "sourdough", "chess openings", "night photography"]


def user_text(turn: int) -> str:
    topic = TOPICS[turn % len(TOPICS)]
    return FACTS.get(turn, f"Question {turn}: tell me something short and useful about {topic}.")


def assistant_text(turn: int) -> str:
    if turn in FACTS:
        return "Thanks, noted."
    topic = TOPICS[turn % len(TOPICS)]
    return (
        f"Here is a short note about {topic}. Start with the basics, practise a little every day, and keep track "
        "of what works. Most beginners try to do too much at once, so pick one small goal and finish it first."
    )


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    assembler.BUDGETS["total"] = 2000
    state = State(session_id=f"long-{datetime.now():%Y%m%d-%H%M%S}", task="", messages=[])
    largest = 0
    for turn in range(1, TURNS + 1):
        state.step, state.task = turn, user_text(turn)
        state.messages.append({"role": "user", "content": state.task})
        messages, breakdown = assembler.build(state)
        largest = max(largest, sum(breakdown.values()))
        assert largest <= 2000, f"turn {turn} is over budget: {breakdown}"
        assert messages[0]["content"] == assembler.SYSTEM_PROMPT
        state.messages.append(LLMResponse(text=assistant_text(turn)).as_message())
    print(f"{TURNS} turns, largest context {largest} tokens\n\nFinal summary:\n{state.summary}")
    print(f"\ntrace: python -m obs.view {state.session_id}")


if __name__ == "__main__":
    main()
