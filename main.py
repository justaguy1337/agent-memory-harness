import sys
from datetime import datetime

from harness.loop import run


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit('usage: python main.py "<task>"')
    sys.stdout.reconfigure(encoding="utf-8")
    session_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    state = run(sys.argv[1], session_id)
    print(state.answer if state.status == "done" else f"FAILED: {state.error}")
    print(f"\n[{state.status}] trace: python -m obs.view {session_id}")
    sys.exit(state.status != "done")


if __name__ == "__main__":
    main()
