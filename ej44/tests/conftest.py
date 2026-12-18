import os
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def pytest_sessionstart(session):
    # prevedi C programe ako nedostaju ili su stariji od izvora
    targets = [t for t in ("evaluator", "anneal") if os.path.exists(os.path.join(HERE, t + ".c"))]
    subprocess.run(["make", "-s", "-C", HERE] + targets, check=True)
