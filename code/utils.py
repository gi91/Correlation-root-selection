"""Progress messages and per-piece checkpoints, so that an interrupted run restarts where it stopped."""
import pickle
from datetime import datetime
from pathlib import Path


def log(message):
    """Print a progress message preceded by the local date and time."""
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}", flush=True)


def checkpointed(path, compute):
    """Return the pickled result at `path` if present; otherwise compute it, save it and return it."""
    path = Path(path)
    if path.exists():
        log(f"Found checkpoint {path.name}; skipping")
        with path.open("rb") as source:
            return pickle.load(source)
    result = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as target:
        pickle.dump(result, target)
    temporary.replace(path)
    return result
