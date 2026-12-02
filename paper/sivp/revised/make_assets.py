"""Generate manuscript tables and figures exclusively from committed evidence."""

import hashlib
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCES = ["sivp_v1_completed_evidence.json", "visual_transfer_20261201.json", "external_timit_20261202.json"]


def main():
    os.environ["SOURCE_DATE_EPOCH"] = "1796169600"
    evidence = {name: json.loads((ROOT / "experiments/results" / name).read_text()) for name in SOURCES}
    output = HERE / "generated"
    output.mkdir(exist_ok=True)
    historical = evidence[SOURCES[0]]
    names = ["Full v1", "Fixed severity", "Without SSM", "Dense attention", "Without attribution",
             "AV-CNN", "CNN--LSTM--Transformer", "Cross-modal Transformer"]
    table = [r"\begin{tabular}{lr}", r"\toprule Model & AUROC (mean $\pm$ SD)\\", r"\midrule"]
    for label, row in zip(names, historical["methods"], strict=True):
        metric = row["metrics"]["detection"]["auroc"]
        table.append(f"{label} & ${metric['mean']:.4f} \\pm {metric['sd']:.4f}$" + r"\\")
    table += [r"\bottomrule", r"\end{tabular}"]
    (output / "table_v1.tex").write_text("\n".join(table) + "\n")
    transfer, external = evidence[SOURCES[1]], evidence[SOURCES[2]]
    models = transfer["reports"]["live_controls"]["models"]
    timing = {row["name"]: row for row in transfer["reports"]["timing"]["results"]}
    table = [r"\begin{tabular}{lrrrr}", r"\toprule Model & Params (M) & AUROC & NN (ms) & Raw (ms)\\", r"\midrule"]
    labels = {"reference": "Reference", "hybrid": "Hybrid (42)", "compact_initial": "Compact",
              "feature_only": "Visual features", "feature_and_relation": "Features + relations"}
    for name, label in labels.items():
        row = timing[name]
        table.append(f"{label} & {row['parameters']/1e6:.3f} & {models[name]['detection']['auroc']:.4f} & "
                     f"{row['neural_ms_median']:.2f} & {row['warm_raw_video_ms_median']:.2f}" + r"\\")
    table += [r"\bottomrule", r"\end{tabular}"]
    (output / "table_compression.tex").write_text("\n".join(table) + "\n")
    labels = {"reference": "Reference", "hybrid_seed42": "Hybrid 42 (primary)",
              "hybrid_seed52": "Hybrid 52", "hybrid_seed62": "Hybrid 62"}
    table = [r"\begin{tabular}{lrrr}", r"\toprule Model & HQ & LQ & Combined\\", r"\midrule"]
    for name, label in labels.items():
        values = [external["summary"]["subsets"][quality]["models"][name]["auroc"]
                  for quality in ("higher_quality", "lower_quality", "combined")]
        table.append(label + " & " + " & ".join(f"{value:.4f}" for value in values) + r"\\")
    table += [r"\bottomrule", r"\end{tabular}"]
    (output / "table_external.tex").write_text("\n".join(table) + "\n")
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(6.85, 2.65), sharey=True)
    for axis, (quality, title) in zip(axes, [("higher_quality", "HQ"), ("lower_quality", "LQ"), ("combined", "Combined")], strict=True):
        for y, (name, label) in enumerate(labels.items()):
            result = external["summary"]["subsets"][quality]["models"][name]
            point, (low, high) = result["auroc"], result["donor_pair_bootstrap_percentile95"]
            axis.errorbar(point, y, xerr=[[point-low], [high-point]], fmt="D" if name == "hybrid_seed42" else "o",
                          color="black" if name in ("reference", "hybrid_seed42") else "0.5", capsize=3, markersize=4)
        axis.set_xlim(.5, .8)
        axis.set_xticks([.5, .6, .7, .8])
        axis.set_title(title)
        axis.set_xlabel("AUROC")
        axis.grid(axis="x", color="0.9")
    axes[0].set_yticks(range(len(labels)), labels.values())
    axes[0].invert_yaxis()
    fig.tight_layout()
    for extension in ("pdf", "eps"):
        fig.savefig(output / ("Fig1_external." + extension), bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.4))
    selected = ["reference", "hybrid", "compact_initial"]
    selected_labels = ["Reference", "Hybrid 42", "Compact"]
    for axis, key, title in zip(axes, ["neural_ms_median", "warm_raw_video_ms_median"],
                               ["Neural forward", "Warm raw-video pipeline"], strict=True):
        bars = axis.bar(selected_labels, [timing[name][key] for name in selected],
                        color=["0.85", "0.55", "1."], edgecolor="black")
        bars[-1].set_hatch("///")
        axis.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
        axis.set_ylim(0, max(timing[name][key] for name in selected)*1.25)
        axis.set_ylabel("Median latency (ms)")
        axis.set_title(title)
    fig.tight_layout()
    for extension in ("pdf", "eps"):
        fig.savefig(output / ("Fig2_latency." + extension), bbox_inches="tight")
    plt.close(fig)
    manifest = {"status": "generated_from_frozen_evidence_not_submission_approval",
                "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "matplotlib_version": matplotlib.__version__,
                "sources": {name: hashlib.sha256((ROOT / "experiments/results" / name).read_bytes()).hexdigest()
                            for name in SOURCES},
                "outputs": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                            for path in sorted(output.iterdir()) if path.suffix in {".tex", ".pdf", ".eps"}}}
    (HERE / "evidence_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
