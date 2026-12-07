import importlib
from pathlib import Path
import sys


REQUIRED_PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "joblib",
    "matplotlib",
]

REQUIRED_RAW_FILES = [
    "players.csv",
    "combine_results.csv",
    "player_career_successes.csv",
    "combine_tracking.csv",
]


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    py_ver = sys.version_info
    print(f"Python: {py_ver.major}.{py_ver.minor}.{py_ver.micro}")
    if (py_ver.major, py_ver.minor) < (3, 11):
        print("ERROR: Python 3.11 or newer is required (recommended: Python 3.13).")
        return 1

    missing_pkgs = []
    for pkg in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "ok")
            print(f"Package {pkg}: {ver}")
        except ImportError:
            missing_pkgs.append(pkg)

    if missing_pkgs:
        print(f"ERROR: Missing packages: {', '.join(missing_pkgs)}")
        return 1

    raw_dir = root / "data" / "raw"
    missing_files = [f for f in REQUIRED_RAW_FILES if not (raw_dir / f).exists()]
    if missing_files:
        print(f"ERROR: Missing raw data files in {raw_dir}: {', '.join(missing_files)}")
        return 1

    print("Environment check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
