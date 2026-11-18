"""Regenerate Task 2 synthetic aggregate CSV/plot; never evaluates real data."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from model.checkpoint import load_checkpoint, model_from_checkpoint
from model.data import load_bundle, make_loader
from model.engine import predict_logits


def summarize(checkpoint_path, output_dir):
    ckpt = load_checkpoint(checkpoint_path)
    if ckpt["config"]["data"]["source"] != "synthetic":
        raise ValueError("This report is strictly a synthetic systems check")
    torch.set_num_threads(ckpt["config"]["runtime"]["num_threads"])
    bundle = load_bundle(ckpt["config"]["data"])
    model = model_from_checkpoint(ckpt)
    rows = predict_logits(model,make_loader(bundle,["train"],32),"cpu")
    logits = torch.tensor([[r["logit_td"],r["logit_asd"]] for r in rows],dtype=torch.float64)
    y = torch.tensor([r["y_true"] for r in rows])
    eval_loss = torch.nn.functional.cross_entropy(logits,y).item()
    train_accuracy = (logits.argmax(1) == y).double().mean().item()
    history = ckpt["history"]
    last = history[-1]
    summary = {"scope":"SYNTHETIC SYSTEMS TEST ONLY", "seed":ckpt["seed"],
               "checkpoint_id":ckpt["checkpoint_id"], "parameter_count":16434,
               "train_samples":len(rows), "validation_samples":len(bundle.indices(["validation"])),
               "best_epoch":ckpt["epoch"], "first_epoch_train_loss":history[0]["train_loss"],
               "best_epoch_train_loss_with_dropout":last["train_loss"],
               "train_eval_loss":eval_loss,"train_eval_accuracy":train_accuracy,
               "validation_loss":last["val_loss"],"validation_balanced_accuracy":last["val_balanced_accuracy"],
               "learning_target_passed":bool(train_accuracy > .9 and last["train_loss"] < .5*history[0]["train_loss"])}
    out = Path(output_dir)
    out.mkdir(parents=True,exist_ok=True)
    with (out / "synthetic_training_summary_v1.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    (out / "synthetic_training_summary_v1.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                         "axes.spines.right":False,"figure.facecolor":"white"})
    fig,axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    epochs = [r["epoch"] for r in history]
    axes[0].plot(epochs,[r["train_loss"] for r in history],label="Train (dropout active)",color="#285A83",lw=2)
    axes[0].plot(epochs,[r["val_loss"] for r in history],label="Validation (eval mode)",color="#C56C38",lw=2)
    axes[0].set(xlabel="Epoch",ylabel="Cross-entropy",title="Optimization check",ylim=(0,None))
    axes[0].legend(frameon=False,fontsize=9)
    axes[1].plot(epochs,[r["val_balanced_accuracy"] for r in history],color="#26756B",lw=2,marker="o",ms=4)
    axes[1].axhline(.9,color="#8C969D",linestyle="--",lw=1,label="90% reference")
    axes[1].set(xlabel="Epoch",ylabel="Validation balanced accuracy",ylim=(0,1.06),title="Deliberately separable fixture")
    axes[1].legend(frameon=False,fontsize=9,loc="lower right")
    for ax in axes:
        ax.grid(axis="y",alpha=.15)
        ax.set_xticks([1,4,8,12])
    fig.suptitle(f"Task 2 | Synthetic systems test | seed {ckpt['seed']}\n64 training + 32 validation samples; not ABIDE results",fontsize=13)
    fig.savefig(out / "synthetic_learning_curve_v1.png",dpi=180)
    fig.savefig(out / "synthetic_learning_curve_v1.svg")
    plt.close(fig)
    print(json.dumps(summary,indent=2))
    return summary


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--output-dir",default="results/task2_synthetic_v1")
    args=parser.parse_args()
    summarize(args.checkpoint,args.output_dir)
