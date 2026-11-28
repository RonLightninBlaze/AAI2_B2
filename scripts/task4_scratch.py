"""Task 4 scratch runs (Pair A): practice on fake data, or rebuild-and-verify, WITHOUT touching the team repo.

    python -m scripts.task4_scratch practice --repo /content/drive/MyDrive/AAI2_B2-main
    python -m scripts.task4_scratch rerun    --repo /content/drive/MyDrive/AAI2_B2-main --scope all

Safety rules (review of PR pair-a-task4-release):
  * all work happens in a NEW local temporary folder (mkdtemp), never inside the repo;
  * the repo is copied WITHOUT the release folder and the reference QC outputs, so nothing ever has to be deleted;
  * every command gets an absolute cwd and runs with check=True: the first error stops everything;
  * this script never deletes, moves or writes anything inside --repo.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

RELEASE_REL = "data/processed/connectivity_release_v1"
# Not copied into the scratch repo: the release itself, the reference QC outputs and old candidates.
SKIP_REL = {RELEASE_REL, "results/release_manifest_v1.json", "report/data_qc_report_v1.md", "results/qc_candidates",
            ".git"}
SKIP_NAMES = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints"}


def check_repo(repo: Path) -> Path:
    repo = Path(repo).resolve(strict=True)
    for marker in ("src/preprocessing.py", "src/release_qc.py", "configs/split_spec_v1.yaml"):
        if not (repo / marker).is_file():
            raise SystemExit(f"{repo} does not look like the team repo (missing {marker})")
    return repo


def new_scratch_dir(repo: Path, base: Path | None = None) -> Path:
    """A fresh, empty folder that is neither inside the repo nor contains it."""
    if base is None:
        base = Path("/content") if Path("/content").is_dir() else Path(tempfile.gettempdir())
    base = Path(base).resolve(strict=True)
    if base == repo or base.is_relative_to(repo):
        raise SystemExit(f"Scratch base {base} is inside the repo {repo} - refusing.")
    scratch = Path(tempfile.mkdtemp(prefix="task4_scratch_", dir=base)).resolve()
    if scratch.is_relative_to(repo) or repo.is_relative_to(scratch):
        raise SystemExit(f"Scratch folder {scratch} overlaps the repo {repo} - refusing.")
    return scratch


def copy_repo(repo: Path, dest: Path) -> Path:
    def ignore(directory, names):
        rel_dir = Path(directory).resolve().relative_to(repo)
        return {n for n in names if n in SKIP_NAMES or (rel_dir / n).as_posix() in SKIP_REL}

    shutil.copytree(repo, dest, ignore=ignore)  # dest must not exist yet
    if (dest / RELEASE_REL).exists():
        raise SystemExit("Release folder was copied into the scratch repo - refusing to continue.")
    return dest


def run(cmd: list[str], cwd: Path, env: dict | None = None) -> None:
    print("$", " ".join(map(str, cmd)), f"   (in {cwd})", flush=True)
    subprocess.run([str(c) for c in cmd], cwd=str(cwd), env={**os.environ, **(env or {})}, check=True)


def practice(repo: Path, scope: str, base: Path | None = None) -> Path:
    repo = check_repo(repo)
    scratch = new_scratch_dir(repo, base)
    work = copy_repo(repo, scratch / "repo")
    fake = scratch / "fake_abide"
    py = sys.executable
    run([py, "-m", "tests.make_synthetic_abide", "--out", fake], work)
    run([py, "-m", "src.audit_abide"], work, {"ABIDE_DATA_DIR": str(fake)})
    run([py, "-m", "src.preprocessing", "--exclude-scope", scope], work, {"ABIDE_DATA_DIR": str(fake)})
    run([py, "-m", "src.release_qc", "report"], work)
    run([py, "-m", "pytest", "-q", "tests/test_data_release.py"], work)
    print(f"Practice finished in {scratch} (fake numbers - never report them). The repo was not touched.")
    return scratch


def rerun(repo: Path, scope: str, base: Path | None = None) -> Path:
    repo = check_repo(repo)
    reference = repo / "results" / "release_manifest_v1.json"
    if not reference.is_file():
        raise SystemExit(f"No reference manifest at {reference} - build and report the release first.")
    if not os.environ.get("ABIDE_DATA_DIR"):
        raise SystemExit("Set ABIDE_DATA_DIR to the real ABIDE data folder first.")
    scratch = new_scratch_dir(repo, base)
    work = copy_repo(repo, scratch / "repo")
    py = sys.executable
    run([py, "-m", "src.preprocessing", "--exclude-scope", scope], work)
    run([py, "-m", "src.release_qc", "verify", "--release", work / RELEASE_REL, "--manifest", reference], work)
    print(f"Rerun finished in {scratch}. The repo was not touched.")
    return scratch


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=("practice", "rerun"))
    ap.add_argument("--repo", type=Path, required=True, help="absolute path of the team repo (only read)")
    ap.add_argument("--scope", choices=("all", "train"), default="all")
    ap.add_argument("--base", type=Path, default=None, help="where to create the scratch folder (default /content)")
    a = ap.parse_args(argv)
    try:
        (practice if a.mode == "practice" else rerun)(a.repo, a.scope, a.base)
    except subprocess.CalledProcessError as e:
        print(f"STOPPED: command failed with exit code {e.returncode}. Nothing in the repo was changed.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
