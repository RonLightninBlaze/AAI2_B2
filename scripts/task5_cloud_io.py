"""Private Task 1 Drive-to-Kaggle transfer, using only the Python standard library."""
import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import tempfile
import zipfile


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative(name):
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError("Archive paths must be nonempty relative POSIX paths")
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in ("", ".", "..") for part in name.split("/")):
        raise ValueError("Archive path escapes its root")
    return path


def pack_task1(audit, raw_dir, configs, output):
    """Copy the original audit, eligible ROI files and frozen source/split configs.

    Nothing is fetched, re-audited, resplit, uploaded or made public. The source
    data are read-only. Excluded rows remain in the original audit unchanged.
    """
    audit, raw_dir, configs, output = map(Path, (audit, raw_dir, configs, output))
    raw_dir = raw_dir.resolve()
    if output.exists():
        raise FileExistsError(output)
    with audit.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"subject_id", "eligible_base", "roi_path"}.issubset(reader.fieldnames or []):
            raise ValueError("Expected original Task 1 audit columns")
        rows = list(reader)
    if not rows:
        raise ValueError("Audit is empty")
    files = {"audit_table_v1.csv": audit}
    eligible = 0
    for row in rows:
        flag = row["eligible_base"].lower().strip()
        if flag not in ("true", "false", "1", "0"):
            raise ValueError("Unrecognized eligible_base value")
        if flag not in ("true", "1"):
            continue
        eligible += 1
        relative = _relative(row["roi_path"])
        source = (raw_dir / str(relative)).resolve()
        if not source.is_relative_to(raw_dir) or not source.is_file():
            raise ValueError(f"Missing or outside-cache ROI file for subject {row['subject_id']}")
        destination = "abide_data/" + str(relative)
        if destination in files:
            raise ValueError("Multiple eligible audit rows refer to one ROI file")
        files[destination] = source
    if not eligible:
        raise ValueError("No eligible ROI files to transfer")
    for name in ("data_source_v1.yaml", "split_spec_v1.yaml", "shift_rules_v1.yaml"):
        source = configs / name
        if not source.is_file():
            raise FileNotFoundError(source)
        files["configs/" + name] = source
    manifest = {
        "schema_version": 1, "scope": "PRIVATE_TASK1_INPUTS_NOT_AN_ACCEPTED_TASK4_RELEASE",
        "audit_rows": len(rows), "eligible_roi_files": eligible,
        "documented_source": {"audit": str(audit), "raw_dir": str(raw_dir), "configs": str(configs)},
        "files": {name: sha256(source) for name, source in sorted(files.items())},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive destination; remove only this incomplete newly-created archive on error.
    archive = zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED)
    try:
        with archive:
            for name, source in sorted(files.items()):
                archive.write(source, "task1_inputs/" + name)
            archive.writestr("task1_inputs/transfer_manifest_v1.json",
                             json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    return {"archive": str(output), "sha256": sha256(output), "audit_rows": len(rows),
            "eligible_roi_files": eligible}


def unpack_task1(archive_path, destination, expected_sha256=None):
    """Verify a private transfer before publishing one immutable extracted folder."""
    archive_path, destination = Path(archive_path), Path(destination)
    if expected_sha256 and sha256(archive_path) != expected_sha256:
        raise ValueError("Transfer archive SHA-256 mismatch")
    if destination.exists():
        raise FileExistsError(destination)
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names):
            raise ValueError("Duplicate archive paths")
        for member in archive.infolist():
            path = _relative(member.filename)
            if path.parts[0] != "task1_inputs" or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError("Archive must contain ordinary files below task1_inputs")
        manifest_name = "task1_inputs/transfer_manifest_v1.json"
        if manifest_name not in names:
            raise ValueError("Transfer archive is missing its manifest")
        manifest = json.loads(archive.read(manifest_name))
        if manifest.get("schema_version") != 1 or not isinstance(manifest.get("files"), dict):
            raise ValueError("Unknown transfer schema")
        expected = {"task1_inputs/" + str(_relative(name)) for name in manifest["files"]}
        expected.add("task1_inputs/transfer_manifest_v1.json")
        if set(names) != expected:
            raise ValueError("Transfer inventory does not match archive")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".task1-transfer-", dir=destination.parent) as directory:
            archive.extractall(directory)
            staged = Path(directory) / "task1_inputs"
            for name, digest in manifest["files"].items():
                if sha256(staged / name) != digest:
                    raise ValueError(f"Transfer checksum mismatch: {name}")
            if destination.exists():
                raise FileExistsError(destination)
            staged.rename(destination)
    return manifest


def write_once(path, content):
    """Rerunnable notebook setup cannot silently change a frozen run's config."""
    path = Path(path)
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError(f"Existing configuration differs: {path}; use a new workspace")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            stream.write(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("pack-task1")
    for name in ("audit", "raw-dir", "configs", "output"):
        pack.add_argument("--" + name, required=True)
    unpack = commands.add_parser("unpack-task1")
    unpack.add_argument("--archive", required=True)
    unpack.add_argument("--output", required=True)
    unpack.add_argument("--sha256")
    args = parser.parse_args()
    if args.command == "pack-task1":
        result = pack_task1(args.audit, args.raw_dir, args.configs, args.output)
    else:
        result = unpack_task1(args.archive, args.output, args.sha256)
        result = {key: result[key] for key in ("scope", "audit_rows", "eligible_roi_files")}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
