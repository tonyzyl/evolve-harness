"""Trusted sandbox worker: map each record through the candidate's features(x).

The harness bootstrap runs this inside bubblewrap after applying OS limits. Only
the candidate and this chunk's inputs are mounted, never labels. The host
validates the returned matrix again.
"""
import importlib.util
import json
import math


def main():
    with open("/input.json") as handle:
        records = json.load(handle)
    spec = importlib.util.spec_from_file_location("candidate", "/candidate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    names, rows = None, []
    for record in records:
        row_names, values = module.features(float(record["x"]))
        row_names, values = list(row_names), [float(value) for value in values]
        if names is None:
            names = row_names
        if row_names != names or len(values) != len(names) or not all(map(math.isfinite, values)):
            raise ValueError("Feature schema changed or values are not finite")
        rows.append(values)
    # A dedicated file keeps ordinary candidate stdout out of the protocol.
    with open("/output/result.json", "w") as handle:
        json.dump({"names": names, "X": rows}, handle, allow_nan=False)


if __name__ == "__main__":
    main()
