"""Build the portable notebook with a deterministic, code-only snapshot of the experiment."""
import base64
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MODEL_COMMIT = "a8d4f5468b5b51e8707145d1a7b20062bea77d7f"
PAIR_A_COMMIT = "a9560b39faf1134a2f3e5e99f8c5131c0ec663b2"


def code_bundle():
    paths = ["model", "evaluation", "src", "configs", "experiments", "scripts", "tests",
             "requirements-kaggle.txt", "notebooks/run_task5_kaggle.ipynb",
             "notebooks/export_task1_drive_to_kaggle.ipynb"]
    original = subprocess.check_output(
        ["git", "archive", "--format=zip", MODEL_COMMIT, *paths], cwd=ROOT)
    with zipfile.ZipFile(io.BytesIO(original)) as archive:
        files = {n: archive.read(n) for n in archive.namelist() if not n.endswith("/")}
    for name in ("scripts/brainnetcnn_colab.py", "tests/test_brainnetcnn_colab.py",
                 "configs/pair_a_pr1_release_manifest.json"):
        files[name] = (ROOT / name).read_bytes()
    versions = {"model_commit": MODEL_COMMIT, "pair_a_commit": PAIR_A_COMMIT,
                "files": {n: sha256(data).hexdigest() for n, data in sorted(files.items())}}
    files["source_revision.json"] = json.dumps(versions, indent=2).encode()
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        for name, data in sorted(files.items()):
            archive.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
    return output.getvalue()


INTRO = """# BrainNetCNN on Colab
Train the optional BrainNetCNN model on Pair A’s AAL-116 connectivity release. Sign into the Google account with Viewer access, add a shortcut to the release folder in **My Drive** named **connectivity_release_v1**, then choose **Runtime → Change runtime type → GPU** and **Run all**. Allow Colab to mount that Drive. The default device setting uses the GPU when available and can also run the pilot on CPU.

The default is the two-epoch **pilot** on the keep variant. It trains on the training split and reports validation loss and balanced accuracy. Checkpoints and participant-level outputs go to your private **My Drive/AAI2_BrainNetCNN** folder. Rerun with the same settings after a disconnect. Use one active session per run.

The notebook includes the private experiment source, its synthetic tests and Pair A’s ten reference checksums from PR #1. Keep your notebook copy restricted. If Pair A delivers different bytes, obtain the matching version of the reference before training."""

SETTINGS = '''#@title Drive settings
from pathlib import Path
from google.colab import drive

RELEASE_FOLDER = "/content/drive/MyDrive/connectivity_release_v1" #@param {type:"string"}
OUTPUT_FOLDER = "/content/drive/MyDrive/AAI2_BrainNetCNN" #@param {type:"string"}
DEVICE = "auto" #@param ["auto", "cuda", "cpu"]
STAGE = "pilot" #@param ["pilot", "production"]
VARIANT = "keep" #@param ["keep", "exclude"]
ACCEPTANCE_FILE = "" #@param {type:"string"}

drive.mount("/content/drive")
if not (Path(RELEASE_FOLDER) / VARIANT / "connectivity.npz").is_file():
    raise FileNotFoundError("Set RELEASE_FOLDER to the shared folder containing keep/ and exclude/.")'''

SETUP = '''#@title Load the bundled experiment code
import base64
import hashlib
import io
import os
import subprocess
import sys
import tempfile
import zipfile

payload = base64.b64decode("PAYLOAD")
if hashlib.sha256(payload).hexdigest() != "DIGEST":
    raise ValueError("The bundled experiment code is incomplete.")
repo = Path(tempfile.mkdtemp(prefix="brainnetcnn-code-", dir="/content"))
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    archive.extractall(repo)
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "-r",
                str(repo / "requirements-kaggle.txt")], check=True)
import torch
from packaging.version import Version
if Version(torch.__version__.split("+")[0]) < Version("2.6"):
    raise RuntimeError("Select a Colab runtime with PyTorch 2.6 or newer.")
if DEVICE == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("Select a GPU runtime, or set DEVICE to auto for CPU fallback.")
print("Available GPU:", torch.cuda.get_device_name() if torch.cuda.is_available() else "none",
      "| PyTorch:", torch.__version__)'''

RUN = '''#@title Verify the release and train
args = [sys.executable, "-u", "-m", "scripts.brainnetcnn_colab",
        "--release", RELEASE_FOLDER, "--output", OUTPUT_FOLDER,
        "--cache", "/content/brainnetcnn-release-v1",
        "--variant", VARIANT, "--stage", STAGE, "--device", DEVICE]
if ACCEPTANCE_FILE:
    args.extend(["--acceptance", ACCEPTANCE_FILE])
env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
           MKL_NUM_THREADS="1", MPLBACKEND="Agg", CUBLAS_WORKSPACE_CONFIG=":4096:8")
with subprocess.Popen(args, cwd=repo, env=env, stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True) as training:
    try:
        for line in training.stdout:
            print(line, end="", flush=True)
        if training.wait():
            raise subprocess.CalledProcessError(training.returncode, args)
    except KeyboardInterrupt:
        training.terminate()
        raise'''

AFTER = """The pilot saves `pilot_validation.json`, `validation_NONFINAL.csv`, training logs and checkpoints under `OUTPUT_FOLDER/VARIANT/pilot/run`.

**Five-seed experiment.** Once Pairs A, B and C freeze these exact release bytes, set **STAGE** to **production** and **ACCEPTANCE_FILE** to the private JSON recording the actual decision. It must include the existing Task 4 fields `record`, `date`, `pair_a`, `pair_b`, `pair_c` plus `variant` and `pair_a_manifest_sha256`. For the reviewed PR #1 inventory that digest is `2525c8818e55ad7a3ea74d23e8633be04e15d14ec4a9e1ea4167f3c41e899594`. Use the real dated agreement for the selected variant.

Run all again. Production checks the test suite, compares the two declared validation settings, freezes the winner, trains seeds 42–46, and verifies the raw-logit exports. The package is in `OUTPUT_FOLDER/VARIANT/production/run`. A different data release needs its own trusted manifest and output folder."""


def main():
    archive = code_bundle()
    setup = SETUP.replace("DIGEST", sha256(archive).hexdigest()).replace(
        "PAYLOAD", base64.b64encode(archive).decode("ascii"))
    cells = []
    for kind, body in (("markdown", INTRO), ("code", SETTINGS), ("code", setup),
                       ("code", RUN), ("markdown", AFTER)):
        cell = {"cell_type": kind, "metadata": {}, "source": body.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[], metadata={"cellView": "form"})
        cells.append(cell)
    notebook = {"nbformat": 4, "nbformat_minor": 0, "metadata": {"accelerator": "GPU",
                "kernelspec": {"name": "python3", "display_name": "Python 3"}}, "cells": cells}
    (ROOT / "notebooks/run_brainnetcnn_colab.ipynb").write_text(json.dumps(notebook, indent=1) + "\n")


if __name__ == "__main__":
    main()
