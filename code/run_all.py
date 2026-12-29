"""Reproduce every table, figure and number of the letter and of its Supplementary Material.

Runs prop2_check.py (Appendix A), fredmd_experiments.py (Table 2, Figure 3, Appendix C), simulations.py (Table 1,
Table B.1, Figure 2), tables.py, figures.py and check.py, which compares 258 displayed numbers with the results and
stops with an error on any mismatch. About 10 minutes on two cores.

Usage: python code/run_all.py [--jobs 2] [--output regenerated]
Run python code/fetch_fredmd.py first.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
from fredmd import verify  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=CODE.parent / "regenerated")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    verify()
    output = args.output.resolve()
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg",
               PYTHONPATH=os.pathsep.join(filter(None, (str(CODE), env.get("PYTHONPATH")))))

    def run(script, *arguments):
        print(f"Running {script}", flush=True)
        subprocess.run([sys.executable, str(CODE / script), *map(str, arguments)], env=env, check=True)

    run("prop2_check.py", output)
    run("fredmd_experiments.py", output, "--jobs", args.jobs)
    run("simulations.py", output, "--jobs", args.jobs)
    run("tables.py", output, output / "tables")
    run("figures.py", output, output / "figures")
    run("check.py", output)


if __name__ == "__main__":
    main()
