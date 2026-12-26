"""Validate the twenty boundary cases against official Accel-Sim chart output."""
import argparse
from pathlib import Path

# (offset, length) in 32-bit words, in copy_boundary.cu launch order.
CASES = [(0, 8), (0, 9), (0, 15), (0, 16), (0, 17), (0, 31), (0, 32),
         (0, 33), (0, 127), (0, 128), (1, 7), (1, 8), (1, 15), (1, 16),
         (3, 37), (5, 64), (0, 1), (0, 4), (0, 63), (0, 65)]


def check(chart):
    found = set()
    for line in chart.read_text().splitlines():
        if not line.startswith("copy_boundary/"):
            continue
        key, hardware, model, _ = line.rsplit(",", 3)
        launch = int(key.split(" (Err=")[0].rsplit("--", 1)[1])
        if launch in found or launch not in range(len(CASES)):
            raise ValueError(f"Unexpected launch index {launch}")
        found.add(launch)
        first, count = CASES[launch]
        end = first + count
        # Count distinct incomplete sectors. Both ends can refer to one.
        partial = set()
        if first % 8:
            partial.add(first // 8)
        if end % 8:
            partial.add(end // 8)
        if float(hardware) != len(partial) or float(model) != len(partial):
            raise ValueError(f"Launch {launch} expected {len(partial)}, "
                             f"measured {hardware}, simulated {model}")
    if len(found) != len(CASES):
        raise ValueError(f"Expected {len(CASES)} launches, found {len(found)}")
    print(f"Verified all {len(found)} first-read miss counts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chart", type=Path)
    check(parser.parse_args().chart)
