"""One symmetric RPS match inside the sandbox; players are not mutually isolated."""
import json
import random
import signal


class DecisionTimeout(Exception):
    pass


def expired(signum, frame):
    raise DecisionTimeout("decision deadline")


def bounded(call, seconds):
    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return call()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def main():
    with open("/input.json") as handle:
        task = json.load(handle)
    job = task["job"]
    players, faults = [], {}
    metrics = [{"valid": 1.0, "opponent_eligible": 1.0, "rock_share": 0.0} for _ in range(2)]
    for seat, key in enumerate(job["players"]):
        namespace = {"__name__": f"player_{seat}"}
        try:
            bounded(lambda: exec(compile(job["sources"][key], f"<player_{seat}>", "exec"), namespace),
                    task["decision_seconds"])
            if not callable(namespace.get("move")):
                raise ValueError("missing move entrypoint")
            players.append(namespace["move"])
        except BaseException as error:
            metrics[seat].update(valid=0.0, opponent_eligible=0.0)
            faults[seat] = type(error).__name__
            players.append(None)
    histories = [[], []]
    rocks, chosen = [0, 0], [0, 0]
    # Case identity, not list index, determines the random stream. Swapping the
    # players keeps the same starting case and seat-specific tremble stream.
    rng = random.Random(json.dumps(job["case"], sort_keys=True))
    points = 0
    rounds = 0
    if not faults:
        for _ in range(task["rounds"]):
            moves = []
            for seat in range(2):
                try:
                    move = bounded(lambda: players[seat]([list(pair) for pair in histories[seat]]),
                                   task["decision_seconds"])
                    if type(move) is not int or move not in (0, 1, 2):
                        raise ValueError("move must be 0, 1 or 2")
                except BaseException as error:
                    metrics[seat]["opponent_eligible"] = 0.0
                    faults[seat] = type(error).__name__
                    break
                rocks[seat] += move == 0
                chosen[seat] += 1
                if rng.random() < task["tremble"]:
                    move = rng.choice((0, 1, 2))
                moves.append(move)
            if faults:
                break
            a, b = moves
            outcome = (a - b) % 3
            points += (outcome == 1) - (outcome == 2)
            histories[0].append([a, b])
            histories[1].append([b, a])
            rounds += 1
    for seat in range(2):
        metrics[seat]["rock_share"] = rocks[seat] / chosen[seat] if chosen[seat] else 0.0
    if faults:
        score = 0.5 if len(faults) == 2 else 0.0 if 0 in faults else 1.0
        termination = "double_forfeit" if len(faults) == 2 else f"player_{next(iter(faults))}_forfeit"
    else:
        score = 1.0 if points > 0 else 0.0 if points < 0 else 0.5
        termination = "completed"
    result = {"game_id": job["game_id"], "score": score, "termination": termination,
              "player_metrics": metrics,
              "evidence": {"rounds_played": rounds, "point_difference": points,
                           "policy_faults": {str(seat): reason for seat, reason in faults.items()}}}
    with open("/output/result.json", "w") as handle:
        json.dump(result, handle, allow_nan=False)


if __name__ == "__main__":
    main()
