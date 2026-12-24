"""Wait until nothing else is using the machine. Other jobs share the caches, memory and clock limits.

``quiet.py <hours>`` exits with 1 if the 1-minute load average is still above ``LIMIT`` after that time.
"""
import os
import sys
import time

LIMIT = 2.0  # The benchmark is one thread, and its own last minute still counts.

deadline = time.monotonic() + 3600 * float(sys.argv[1])
told = False
while os.getloadavg()[0] > LIMIT:
    if time.monotonic() > deadline:
        sys.exit(f"still busy: load average {os.getloadavg()[0]:.1f}")
    if not told:
        print(f"waiting for a quiet machine, load average {os.getloadavg()[0]:.1f}", flush=True)
        told = True
    time.sleep(10)
