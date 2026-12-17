"""Trusted sandbox worker: the candidate's move(history) against every league opponent.

The harness bootstrap runs this inside bubblewrap after applying OS limits. All
players share this one process, so it enforces the game protocol, not isolation
between players. A candidate fault fails the run; an opponent fault forfeits
that opponent's move.
"""
import importlib.util
import json
import random

MOVES = (0, 1, 2)  # rock, paper, scissors


def history(mine, theirs):
    return [[a, b] for a, b in zip(mine, theirs)]


def main():
    with open("/input.json") as handle:
        task = json.load(handle)
    spec = importlib.util.spec_from_file_location("candidate", "/candidate.py")
    candidate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(candidate)
    results, rock, chosen, faults = [], 0, 0, 0
    for index, code in enumerate(task["opponents"]):
        namespace = {"__name__": f"opponent_{index}"}
        exec(compile(code, f"<opponent_{index}>", "exec"), namespace)
        wins = draws = losses = 0
        for seed in task["seeds"]:
            rng = random.Random(f"{seed}:{index}")
            mine, theirs = [], []
            for _ in range(task["rounds"]):
                a = candidate.move(history(mine, theirs))
                if type(a) is not int or a not in MOVES:
                    raise ValueError("move(history) must return 0, 1 or 2")
                try:
                    b = namespace["move"](history(theirs, mine))
                    b = b if type(b) is int and b in MOVES else None
                except Exception:
                    b = None
                rock, chosen = rock + (a == 0), chosen + 1
                if rng.random() < task["tremble"]:
                    a = rng.choice(MOVES)
                if b is None:
                    faults, wins = faults + 1, wins + 1
                    b = rng.choice(MOVES)
                else:
                    if rng.random() < task["tremble"]:
                        b = rng.choice(MOVES)
                    outcome = (a - b) % 3
                    wins, draws, losses = wins + (outcome == 1), draws + (outcome == 0), losses + (outcome == 2)
                mine.append(a)
                theirs.append(b)
        results.append([wins, draws, losses])
    # A dedicated file keeps ordinary candidate stdout out of the protocol.
    with open("/output/result.json", "w") as handle:
        json.dump({"results": results, "rock_share": rock / chosen, "opponent_faults": faults}, handle)


if __name__ == "__main__":
    main()
