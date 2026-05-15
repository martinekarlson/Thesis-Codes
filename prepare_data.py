"""
Check that the local dataset folders have the expected structure.

The datasets are not included in this repository. Set the dataset paths with
environment variables and run this script before training:

    HYSER_DATASET_DIR=/path/to/hyser_1dof \
    CT_DATASET_DIR=/path/to/ContinuousTransitions \
    SGT_DATASET_DIR=/path/to/sgt \
    python prepare_data.py
"""

import os
import sys
from pathlib import Path


HYSER_DIR = Path(os.environ.get("HYSER_DATASET_DIR", "/path/to/hyser_1dof"))
CT_DIR = Path(os.environ.get("CT_DATASET_DIR", "/path/to/ContinuousTransitions"))
SGT_DIR = Path(os.environ.get("SGT_DATASET_DIR", "/path/to/sgt"))


DATASET_NOTES = {
    "hyser": """
Hyser 1DOF
Expected folder layout:
  <HYSER_DATASET_DIR>/
  ├── subject01_session1/
  ├── subject01_session2/
  ├── subject02_session1/
  └── ... through subject20_session2/
""",
    "ct": """
ContinuousTransitions
Expected files:
  P02.hdf5, P03.hdf5, ..., P47.hdf5
  P16 and P24 are absent, giving 43 subjects in total.
""",
    "sgt": """
SGT multi-DOF
Expected folder layout:
  <SGT_DATASET_DIR>/
  ├── subject-001/
  │   ├── within-sgt/
  │   └── combined-sgt/
  └── ... through subject-016/

The script also accepts a layout where the subject folders are inside a
current/ subfolder.
""",
}


def check_hyser(path: Path) -> bool:
    print("Checking Hyser 1DOF")
    if not path.is_dir():
        print(f"  missing directory: {path}")
        print(DATASET_NOTES["hyser"])
        return False

    missing = []
    for subject_id in range(1, 21):
        for session in ("session1", "session2"):
            folder = path / f"subject{subject_id:02d}_{session}"
            if not folder.is_dir():
                missing.append(folder.name)

    if missing:
        print(f"  missing {len(missing)} expected folders")
        print("  examples:", ", ".join(missing[:8]))
        print(DATASET_NOTES["hyser"])
        return False

    print("  ok")
    return True


def check_ct(path: Path) -> bool:
    print("Checking ContinuousTransitions")
    if not path.is_dir():
        print(f"  missing directory: {path}")
        print(DATASET_NOTES["ct"])
        return False

    files = sorted(path.glob("*.hdf5"))
    if len(files) < 43:
        print(f"  found {len(files)} .hdf5 files; expected 43")
        print(DATASET_NOTES["ct"])
        return False

    print("  ok")
    return True


def resolve_sgt_root(path: Path) -> Path:
    current = path / "current"
    return current if current.is_dir() else path


def check_sgt(path: Path) -> bool:
    print("Checking SGT multi-DOF")
    if not path.is_dir():
        print(f"  missing directory: {path}")
        print(DATASET_NOTES["sgt"])
        return False

    root = resolve_sgt_root(path)
    missing_subjects = []
    for subject_id in range(1, 17):
        subject_dir = root / f"subject-{subject_id:03d}"
        if not subject_dir.is_dir():
            missing_subjects.append(subject_dir.name)
            continue
        for subfolder in ("within-sgt", "combined-sgt"):
            if not (subject_dir / subfolder).is_dir():
                missing_subjects.append(f"{subject_dir.name}/{subfolder}")

    if missing_subjects:
        print(f"  missing {len(missing_subjects)} expected folders")
        print("  examples:", ", ".join(missing_subjects[:8]))
        print(DATASET_NOTES["sgt"])
        return False

    print("  ok")
    return True


def main() -> int:
    checks = [
        check_hyser(HYSER_DIR),
        check_ct(CT_DIR),
        check_sgt(SGT_DIR),
    ]

    if all(checks):
        print("\nAll dataset folders look ready.")
        return 0

    print("\nOne or more dataset folders are missing or incomplete.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
