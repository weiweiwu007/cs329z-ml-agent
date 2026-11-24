"""Reproduce the CIFAR-100 seed-2 round-1 screening example from recorded results."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

NAME = "cifar100-seed2-screening"
RECIPES = ("8618c6e6fac91cee492642679c1be622040d8a65e18c65a18c2f6056e4cac37a",
           "d10fd7e74c4a30d8481055e70b53b08f5420c206e6ce2f3d9e5739791d3dc9ff")
COLORS = ("#0072B2", "#B64E19")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def collect(study):
    base = study / "runs/cifar100/seed-2"
    sources, checks, curves = {}, [], {}
    def record(path, expected=None):
        value = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected is not None:
            require(value == expected, f"Source hash mismatch for {path}")
        sources[str(path.relative_to(study))] = value
        return value
    def read(path, expected=None):
        record(path, expected)
        return json.loads(path.read_text())
    protocol = read(study / "protocol.json")
    manifests = [read(base/arm/"manifest.json") for arm in ("A", "C")]
    for arm, m in zip(("A","C"), manifests, strict=True):
        require((m["task"], m["seed"], m["arm"], m["protocol_hash"]) ==
                ("cifar100", 2, arm, digest(protocol)), "Wrong task, arm or protocol")
    for k in ("task_hash", "dataset_hash", "baseline_receipt", "starting_model_hash"):
        require(manifests[0][k] == manifests[1][k], f"Different {k} between arms")
    plans = [read(base/a/"round-0001/plan.json")["candidates"] for a in ("A","C")]
    require(plans[0] == plans[1] and tuple(c["recipe_hash"] for c in plans[0]) == RECIPES,
            "Workflows used different recipes or candidate order")
    decision = read(base/"C/round-0001/promotion.json")
    require((decision["index"], decision["metric"], decision["candidate_hash"])
            == (1, "accuracy", RECIPES[0]), "Unexpected promotion decision")
    ref_labels, ref_ids = None, None
    for arm, candidate, stage, epochs in [("A",1,"full",100), ("A",2,"full",100),
                                            ("C",1,"screen",50), ("C",2,"screen",50),
                                            ("C",1,"promotion",100)]:
        folder = base/arm/"round-0001"/f"candidate-{candidate:03d}"/stage
        result = read(folder/"result.json")
        hashes = result["artifact_hashes"]
        init = read(folder/"initialization.json", hashes["initialization.json"])
        require(init["starting_model_hash"] == manifests[0]["starting_model_hash"] and init["seed"] == 2,
                "Initial model or seed differs")
        recipe = read(folder/"recipe.json", hashes["recipe.json"])
        require(recipe == plans[0][candidate-1]["recipe"] and digest(recipe) == RECIPES[candidate-1],
                "Trained recipe differs from frozen plan")
        raw = read(folder/"learning_curve.json", hashes["learning_curve.json"])
        require([r["epoch"] for r in raw] == list(range(1, epochs+1)), "Incomplete curve")
        scores = [float(r["accuracy"]) for r in raw]
        require(result["status"] == ("screened" if stage=="screen" else "completed")
                and scores[-1] == result["metrics"]["accuracy"], "Endpoint differs from its result")
        curves[arm,candidate,stage] = scores
        for epoch in ((50,100) if arm == "A" else (epochs,)):
            rel = f"epochs/epoch-{epoch:04d}.outputs.npz"
            number = record(folder/rel, hashes[rel])
            with np.load(folder/rel,allow_pickle=False) as npz:
                logits, labels, ids = npz["logits"], npz["labels"], npz["row_id"]
                require(int(npz["epoch"]) == epoch and logits.shape == (5000,100)
                        and logits.dtype == np.float32 and np.isfinite(logits).all()
                        and labels.shape == ids.shape == (5000,) and len(np.unique(ids)) == 5000,
                        "Unexpected raw validation output")
                if ref_labels is None:
                    ref_labels, ref_ids = labels.copy(), ids.copy()
                require(np.array_equal(ref_labels, labels) and np.array_equal(ref_ids, ids),
                        "Validation labels or row order changed between endpoints")
                correct = int((logits.argmax(1) == labels).sum())
            require(correct / len(labels) == scores[epoch-1], "Accuracy disagrees with raw logits")
            checks.append({"arm":arm, "candidate":candidate, "stage":stage,"epoch":epoch,
                           "correct":correct,"validation_examples":len(labels),"artifact":str((folder/rel).relative_to(study)),
                           "sha256":number})
    for i in (1,2):
        require(curves["A",i,"full"][:50] == curves["C",i,"screen"],
                "Halfway learning curves differ across A and C")
    require(curves["C",1,"promotion"] == curves["A",1,"full"],
            "Promoted model follows a different measured accuracy trajectory")
    require(decision["score"] == curves["C",1,"screen"][-1] > curves["C",2,"screen"][-1]
            and curves["A",1,"full"][-1] < curves["A",2,"full"][-1], "Ranking did not reverse")
    rows = [{"epoch":i+1,"A_candidate1_full_accuracy":curves["A",1,"full"][i],
             "A_candidate2_full_accuracy":curves["A",2,"full"][i],
             "C_candidate1_screen_accuracy":curves["C",1,"screen"][i] if i < 50 else "",
             "C_candidate2_screen_accuracy":curves["C",2,"screen"][i] if i < 50 else "",
             "C_candidate1_promotion_accuracy":curves["C",1,"promotion"][i] if i >= 50 else ""}
            for i in range(100)]
    evidence = {"study":protocol["study_id"], "task":"cifar100", "seed":2, "round":1,
                "metric":"validation top-1 accuracy", "recipe_sha256":RECIPES,
                "training_recipes":[x["recipe"] for x in plans[0]], "decision":decision,
                "shared_initial_model_hash":manifests[0]["starting_model_hash"],
                "shared_dataset_hash":manifests[0]["dataset_hash"], "protocol_hash":digest(protocol),
                "csv_definition":"One row per epoch. Accuracy is stored on the 0–1 scale. Blank cells denote stages not run. C dropped candidate 2 after epoch 50. A trained both candidates to epoch 100. C continued only candidate 1.",
                "selection":"One observed screening-rank reversal in the first round of CIFAR-100 seed 2. This is an illustrative case, not an estimate of frequency.",
                "raw_validation_checks":checks, "source_file_sha256":sources}
    return rows, evidence


def plot(rows, out):
    epoch = [int(r["epoch"]) for r in rows]
    require(epoch == list(range(1,101)), "Plot needs 100 measured epochs")
    scores = np.array([[float(r[f"A_candidate{i}_full_accuracy"]) * 100 for r in rows] for i in (1,2)])
    mid, end = scores[:,49], scores[:,-1]
    fig, ax = plt.subplots(figsize=(11.2,5.8))
    fig.subplots_adjust(left=.083, right=.67, top=.735, bottom=.195)
    fig.text(.035,.945,"The halfway leader finished second",weight="bold",fontsize=22,color="#203039")
    fig.text(.036,.887,"CIFAR-100  ·  Seed 2  ·  Round 1  ·  Two candidates with the same starting weights",
             color="#4D606A",fontsize=10.5)
    handles=[]
    for n,(color,style,label) in enumerate(zip(COLORS,["-","--"],
            ["Candidate 1   Color augmentation + label smoothing (0.05)",
             "Candidate 2   Dropout (0.2) + weight decay (0.001)"], strict=True)):
        ax.plot(epoch,scores[n],c=color,ls=style,lw=1.75)
        handles.append(Line2D([],[],color=color,ls=style,lw=2.4,label=label))
        ax.scatter([50,100],[mid[n],end[n]],facecolor="white",edgecolor=color,s=39,linewidth=1.6,zorder=4)
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.033,.857),
               frameon=False,ncol=2,fontsize=9,columnspacing=2.4,handlelength=2.4)
    ax.set(xlim=(0,103), ylim=(0,84), xlabel="Training epoch",ylabel="Validation accuracy (%)")
    ax.set_xticks([1,25,50,75,100]); ax.set_yticks([0,20,40,60,80])
    ax.grid(axis="y",c="#E0E6E9",lw=.8)
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#A5B2BA")
    ax.tick_params(colors="#45555F")
    ax.axvline(50,ls=":",c="#65747D",lw=1.35,zorder=0)
    ax.text(50,.025," C selects candidate 1",transform=ax.get_xaxis_transform(),ha="left",va="bottom",
            color="#586872",fontsize=9)
    fig.text(.71,.704,"At epoch 50",fontsize=14,weight="bold",color="#203039")
    fig.text(.71,.574,"At epoch 100",fontsize=14,weight="bold",color="#203039")
    for ypos,values in [(0.654,mid),(0.524,end)]:
        for ix, value in enumerate(values):
            fig.text(.71+.119*ix,ypos,f"{ix+1}: {value:.2f}%",color=COLORS[ix],fontsize=12,weight="bold")
    fig.text(.71,.413,f"Candidate 1 led by {mid[0]-mid[1]:.2f} points\nat the screening decision.",
             fontsize=11,linespacing=1.4,color="#33454F")
    fig.text(.71,.29,f"Candidate 2 finished ahead\nby {end[1]-end[0]:.2f} points.",
             fontsize=11,linespacing=1.4,color="#33454F")
    fig.text(.036,.078,"Workflow C stopped candidate 2 at epoch 50. Workflow A trained both to epoch 100 and independently measured candidate 2’s finish.",
             fontsize=9.8,color="#465760")
    fig.text(.036,.039,"The lines show A’s measured accuracy at every epoch. C recorded the same accuracy for both candidates through epoch 50.",
             fontsize=9.2,color="#536670")
    for ext in ("png","pdf"):
        fig.savefig(out/f"{NAME}.{ext}",dpi=190)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",type=Path,help="Study root with the original stage files")
    parser.add_argument("--out",type=Path,required=True,help="Figure and evidence directory")
    args=parser.parse_args()
    data=args.out/f"{NAME}.csv"
    if args.study:
        rows,evidence=collect(args.study)
        args.out.mkdir(parents=True,exist_ok=True)
        with data.open("w",newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
        evidence["csv_sha256"]=hashlib.sha256(data.read_bytes()).hexdigest()
        (args.out/f"{NAME}.sources.json").write_text(json.dumps(evidence,indent=2)+"\n")
    else:
        evidence=json.loads((args.out/f"{NAME}.sources.json").read_text())
        require(hashlib.sha256(data.read_bytes()).hexdigest()==evidence["csv_sha256"],"CSV differs from verified data")
        with data.open(newline="") as handle:
            rows=list(csv.DictReader(handle))
    plot(rows,args.out)


if __name__=="__main__":
    main()
