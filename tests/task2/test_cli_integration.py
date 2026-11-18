import csv
from pathlib import Path
import subprocess
import sys
import yaml


def test_clean_process_train_resume_export(tiny_config,tmp_path):
    root = Path(__file__).resolve().parents[2]
    config=tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(tiny_config),encoding="utf-8")
    def command(*args):
        result=subprocess.run([sys.executable,"-m","model.train",*args],cwd=root,
                              capture_output=True,text=True,timeout=120)
        assert result.returncode == 0,result.stdout + result.stderr
        return result
    command("train","--config",str(config),"--device","cpu","--stop-after-epochs","1")
    run=Path(tiny_config["output"]["checkpoint_dir"]) / tiny_config["experiment_id"] / "seed42"
    command("train","--config",str(config),"--device","cpu","--resume",str(run / "last.pt"))
    predictions=tmp_path / "cli_predictions.csv"
    command("export","--checkpoint",str(run / "best.pt"),"--splits","train","validation","--output",str(predictions))
    with predictions.open(newline="") as f:
        rows=list(csv.DictReader(f))
    assert len(rows) == 8 and {r["split"] for r in rows} == {"train","validation"}
