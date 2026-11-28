"""Read Pair A's private Drive handoff and run Task 5 from a local Colab runtime."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import yaml

from scripts.task5_cloud_io import write_once
from src.release_validation import sha256_file, validate_release, write_release_manifest

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "configs/pair_a_pr1_release_manifest.json"
REFERENCE_SHA256 = "2525c8818e55ad7a3ea74d23e8633be04e15d14ec4a9e1ea4167f3c41e899594"
VARIANT_FILES = ("connectivity.npz", "split_manifest_v1.csv", "exclusions_v1.csv", "train.yaml")


def verify_submission(source):
    """Check the mounted folder against the reference distributed with the notebook."""
    # Git may materialize this text file with CRLF on Windows; authenticate its
    # canonical repository bytes so the same reviewed reference works cross-platform.
    reference_bytes = REFERENCE.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(reference_bytes).hexdigest() != REFERENCE_SHA256:
        raise ValueError("The bundled reference differs from the reviewed Task 4 manifest.")
    manifest = json.loads(REFERENCE.read_text())
    expected = {"release_info_v1.json", "roi_qc_v1.csv"}
    expected.update(f"{v}/{f}" for v in ("keep", "exclude") for f in VARIANT_FILES)
    if manifest["checks_passed"] != "40/40" or set(manifest["files"]) != expected:
        raise ValueError("Incomplete Task 4 QC evidence or file inventory.")
    for name, entry in manifest["files"].items():
        path = source / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name} in {source}. Select the folder containing keep/ and exclude/.")
        if path.stat().st_size != entry["bytes"] or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Pair A release checksum mismatch: {name}")
    return manifest


def staged_release(source, destination, variant, acceptance=None):
    manifest = verify_submission(source)
    directory = destination / variant
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as scratch:
        staged = Path(scratch) / variant
        staged.mkdir()
        for name in VARIANT_FILES:
            shutil.copyfile(source / variant / name, staged / name)
            if sha256_file(staged / name) != manifest["files"][f"{variant}/{name}"]["sha256"]:
                raise ValueError(f"File changed during staging: {variant}/{name}")
        rules = yaml.safe_load((ROOT / "configs/shift_rules_v1.yaml").read_text())["age_shift"]
        protocol = {"age_shift": next(rule for rule in rules["candidates"] if rule["name"] == "A1"),
                    "gate": rules["gate"]}
        info = write_release_manifest(
            staged, manifest["release_id"] + "_" + variant, kind="abide", protocol=protocol,
            provenance={"pair_a_manifest_sha256": REFERENCE_SHA256, "variant": variant},
            acceptance=acceptance,
        )
        if info["participants"] != manifest["n_participants"][variant] or info["post_qc_gate_failures"]:
            raise ValueError("Participant count or post-QC cohort checks failed.")
        if directory.exists():
            validate_release(directory, expected_release_sha256=info["release_sha256"])
        else:
            staged.rename(directory)
    return directory, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--stage", choices=("pilot", "production"), default="pilot")
    parser.add_argument("--variant", choices=("keep", "exclude"), default="keep")
    parser.add_argument("--acceptance", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu", "auto"), default="cuda")
    args = parser.parse_args()
    os.chdir(ROOT)
    from experiments.task5_production import run_pilot, run_plan, verify_package
    from model.train import resolve_device
    from model.config import load_config

    device = resolve_device(args.device)
    if any(p.resolve().is_relative_to(args.release.resolve()) for p in (args.output, args.cache)):
        raise ValueError("Use a separate writable output and local cache outside Pair A's release.")
    acceptance = None
    if args.stage == "production":
        if args.acceptance is None:
            raise ValueError("Production needs the team's dated freeze record for this release and variant. Use pilot until sign-off.")
        acceptance = json.loads(args.acceptance.read_text())
        if (acceptance.get("pair_a_manifest_sha256") != REFERENCE_SHA256
                or acceptance.get("variant") != args.variant):
            raise ValueError("The freeze record must identify this Task 4 manifest and variant.")
    release, info = staged_release(args.release, args.cache / args.stage, args.variant, acceptance)
    print(f"Verified all ten Pair A files; {args.variant}: {info['participants']} participants, {info['status']}.", flush=True)
    workspace = args.output / args.variant / args.stage
    write_once(workspace / "source_revision.json", (ROOT / "source_revision.json").read_text())
    base = load_config(ROOT / "configs/brainnetcnn_small_v1.yaml")
    base["runtime"]["device"] = str(device)
    base_path = workspace / "brainnetcnn.yaml"
    write_once(base_path, yaml.safe_dump(base, sort_keys=False))
    plan = yaml.safe_load((ROOT / "configs/brainnetcnn_production_v1.yaml").read_text())
    plan.update(mode="production" if acceptance else "NONFINAL", base_config=str(base_path),
                release_dir=str(release), release_sha256=info["release_sha256"],
                manifest_sha256=info["manifest_sha256"], output_dir=str(workspace / "run"))
    plan_path = workspace / "plan.yaml"
    write_once(plan_path, yaml.safe_dump(plan, sort_keys=False))
    if args.stage == "pilot":
        summary = run_pilot(plan_path)
        print("Pilot validation:", summary["validation"])
    else:
        validate_release(release, require_accepted=True)
        subprocess.run([sys.executable, "-m", "pytest", "tests", "-q"], check=True,
                       env=dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"))
        run_plan(plan_path)
        verify_package(plan_path)
    print("Private outputs:", workspace / "run")


if __name__ == "__main__":
    main()
