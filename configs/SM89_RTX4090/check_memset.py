"""Check a matched Streamcluster run using the official trace and raw plots."""
import argparse
from pathlib import Path


def misses(folder):
    files = list(folder.glob("l2-read-misses.*.kernel.raw.csv"))
    if len(files) != 1:
        raise ValueError("Expected one L2 read miss chart per experiment")
    result = {}
    for line in files[0].read_text().splitlines():
        if not line.startswith("streamcluster-rodinia-2.0-ft/"):
            continue
        name, hw, sim, _ = line.rsplit(",", 3)
        key = name.split(" (Err=")[0]
        if key in result:
            raise ValueError(f"Repeated launch identifier {key}")
        result[key] = (float(hw), float(sim))
    return result


def check(trace, control, replay):
    commands = trace.read_text().splitlines()
    clears = 0
    launches = 0
    for line in commands:
        if line.startswith("MemsetD8,"):
            _, address, length = line.split(",")
            assert int(address, 16) and int(length) > 0
            clears += 1
        if line.startswith("kernel-"):
            assert clears == 2, f"Expected two clears before launch {launches + 1}"
            clears = 0
            launches += 1
    before, after = misses(control), misses(replay)
    assert launches and not clears and len(before) == launches
    assert list(before) == list(after)
    assert all(before[k][0] == after[k][0] for k in before)
    errors = [sum(abs(hw - sim) for hw, sim in data.values())
              for data in (before, after)]
    print(f"{launches} launches, absolute sector error {errors[0]} -> {errors[1]}")
    assert errors[1] < errors[0], "Check whether the reference used warm caches"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Streamcluster kernelslist.g")
    parser.add_argument("control", type=Path, help="Control correl-html folder")
    parser.add_argument("replay", type=Path, help="Patched correl-html folder")
    args = parser.parse_args()
    check(args.trace, args.control, args.replay)
