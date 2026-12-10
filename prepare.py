"""
Enumerate the facet normals (Appendix A of the paper) and save the conditions in
data/<in_A>_<out_A>_<out_B>.json (optional: the Checker does the same with mode="enumerate").
Long runs are best started in a screen or tmux session:

    python prepare.py 2 4 4                              # in_A = 2, out_A = 4, out_B = 4
    python prepare.py 3 4 4 --threads 60 --max-memory-gb 150

--threads        cores used by Normaliz (default 4)
--max-memory-gb  stop cleanly instead of using more memory than this (default 8)

Each finished level (2, 3, ... outcomes of Bob) is saved. If you stop it, or the memory
limit is reached, the level in progress is lost; running the same command again
starts from that level.
"""
import argparse
import os
from onesided.enumeration import run_enumeration

parser = argparse.ArgumentParser()
parser.add_argument("in_A", type=int)
parser.add_argument("out_A", type=int)
parser.add_argument("out_B", type=int)
parser.add_argument("--threads", type=int, default=4)
parser.add_argument("--max-memory-gb", type=float, default=8)
args = parser.parse_args()

data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
sc = run_enumeration(args.in_A, args.out_A, args.out_B, data_dir,
                     threads=args.threads, max_memory_gb=args.max_memory_gb)
if sc is not None:
    print(f"complete: {len(sc.conditions)} conditions")
