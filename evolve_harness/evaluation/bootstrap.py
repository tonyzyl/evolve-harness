"""Trusted sandbox entry: apply OS limits from /limits.json, then run /worker.py.

Mounted read-only inside bubblewrap next to the problem's worker, which reads
/input.json, imports /candidate.py and writes JSON to /output/result.json.
"""
import json
import os
import resource
import runpy
import sys

sys.path.insert(0, "/packages")
with open("/limits.json") as handle:
    LIMITS = json.load(handle)

# Apply limits before importing or executing candidate code.
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
resource.setrlimit(resource.RLIMIT_CPU, (LIMITS["cpu_seconds"], LIMITS["cpu_seconds"]))
resource.setrlimit(resource.RLIMIT_AS, (LIMITS["address_bytes"], LIMITS["address_bytes"]))
resource.setrlimit(resource.RLIMIT_FSIZE, (LIMITS["result_bytes"], LIMITS["result_bytes"]))
resource.setrlimit(resource.RLIMIT_NOFILE, (LIMITS["open_files"], LIMITS["open_files"]))
resource.setrlimit(resource.RLIMIT_NPROC, (LIMITS["processes"], LIMITS["processes"]))

runpy.run_path("/worker.py", run_name="__main__")

# A separate file keeps ordinary worker/candidate output out of the protocol.
usage = resource.getrusage(resource.RUSAGE_SELF)
children = resource.getrusage(resource.RUSAGE_CHILDREN)
with open("/output/usage.json", "w") as handle:
    json.dump({"cpu_seconds": usage.ru_utime + usage.ru_stime + children.ru_utime + children.ru_stime}, handle)

# Trusted opt-in for one disposable job per namespace. Python's normal exit
# joins non-daemon threads, which cannot cancel timed-out submitted code.
# The host waits for Bubblewrap/PID-namespace disposal before accepting results.
if LIMITS.get("terminate_on_return", False):
    os._exit(0)
