import argparse
import re
import sys
from pathlib import Path

import matplotlib

if "--show" not in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STAGE_KEYS = ["blur3", "gray", "blur1", "resize", "sobel"]
STAGE_NAMES = {
    "blur3": "Three channel gaussian blur",
    "gray": "RGB to Grayscale",
    "blur1": "One channel gaussian blur",
    "resize": "Image resize",
    "sobel": "Sobel edge filter",
}
NAME_TO_KEY = {v: k for k, v in STAGE_NAMES.items()}
STAGE_LABELS = {"blur3": "3-ch blur", "gray": "Grayscale", "blur1": "1-ch blur", "resize": "Resize", "sobel": "Sobel"}
KERNEL_METRICS = {
    "blur3": "Running the gaussian blur kernel (3 channel blur)",
    "blur1": "Running the gaussian blur kernel (1 channel blur)",
    "resize": "Running the resize kernel (3 channel resize)",
    "sobel": "Running the sobel kernel (sobel)",
}
PARAMS = ["threads", "use_tiling", "tile_w", "tile_h", "block_x", "block_y", "coarsen"]
STAGE_COLORS = {"blur3": "#1f77b4", "gray": "#7f7f7f", "blur1": "#ff7f0e", "resize": "#2ca02c", "sobel": "#d62728"}
PROGRAM_COLORS = {
    "naive_c": "#9ecae1",
    "naive_c_cu": "#6baed6",
    "naive_cuda": "#74c476",
    "optimized_c": "#3182bd",
    "optimized_c_cu": "#08519c",
    "optimized_cuda": "#238b45",
}
PHASE_COLORS = {"alloc": "#9467bd", "h2d": "#ff7f0e", "kernel": "#2ca02c", "d2h": "#d62728", "free": "#8c564b", "other": "#bbbbbb"}
PHASE_LABELS = {"alloc": "cudaMalloc", "h2d": "copy CPU to GPU", "kernel": "kernel", "d2h": "copy GPU to CPU", "free": "cudaFree", "other": "other / launch overhead"}

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True, "font.size": 9})


def load_summary(path):
    s = pd.read_csv(path)
    for c in PARAMS:
        s[c] = pd.to_numeric(s[c], errors="coerce")
    return s


def stage_rows(s):
    h = s[s["metric"].isin(NAME_TO_KEY.keys())].copy()
    h["stage"] = h["metric"].map(NAME_TO_KEY)
    return h


def stage_totals(h):
    p = h.pivot_table(index="config_id", columns="stage", values="median", aggfunc="first")
    for k in STAGE_KEYS:
        if k not in p.columns:
            p[k] = np.nan
    p = p.dropna(subset=STAGE_KEYS)
    p["total"] = p[STAGE_KEYS].sum(axis=1)
    return p


def series_for(h, config_id):
    sub = h[h["config_id"] == config_id].set_index("stage")
    return sub.reindex(STAGE_KEYS)


def err_from(sub):
    med = sub["median"].values
    return [np.clip(med - sub["q1"].values, 0, None), np.clip(sub["q3"].values - med, 0, None)]


def best_config(h):
    t = stage_totals(h)
    if t.empty:
        return None
    return t["total"].idxmin()


def cuda_label(row):
    return "%dx%d %s c%d" % (row["block_x"], row["block_y"], "tiled" if row["use_tiling"] == 1 else "untiled", row["coarsen"])


def tile_label(row):
    if row["use_tiling"] == 0:
        return "untiled"
    if row["tile_w"] >= 100000:
        return "row control\n(1 row/tile)"
    return "%dx%d" % (row["tile_w"], row["tile_h"])


def save(fig, out_dir, name, show):
    path = out_dir / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    print("wrote", path)
    if not show:
        plt.close(fig)


def plot_naive(s, out_dir, show):
    h = stage_rows(s[s["group"] == "naive"])
    progs = [p for p in ["naive_c", "naive_c_cu", "naive_cuda"] if p in set(h["program"])]
    if not progs:
        print("skip naive plot: no data")
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(STAGE_KEYS))
    width = 0.8 / len(progs)
    base = series_for(h, h[h["program"] == progs[0]]["config_id"].iloc[0])
    for i, p in enumerate(progs):
        sub = series_for(h, h[h["program"] == p]["config_id"].iloc[0])
        axes[0].bar(x + (i - (len(progs) - 1) / 2) * width, sub["median"].values, width, yerr=err_from(sub), capsize=3, label=p, color=PROGRAM_COLORS[p])
        if i > 0:
            ratio = base["median"].values / sub["median"].values
            bars = axes[1].bar(x + (i - 1 - (len(progs) - 2) / 2) * (0.8 / max(len(progs) - 1, 1)), ratio, 0.8 / max(len(progs) - 1, 1), label=p + " vs " + progs[0], color=PROGRAM_COLORS[p])
            for b, r in zip(bars, ratio):
                axes[1].text(b.get_x() + b.get_width() / 2, r, "%.2fx" % r if r < 10 else "%.0fx" % r, ha="center", va="bottom", fontsize=8)
    axes[0].set_yscale("log")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([STAGE_LABELS[k] for k in STAGE_KEYS])
    axes[0].set_ylabel("median time (s), log scale; bars = IQR")
    axes[0].set_title("Naive implementations: time per stage")
    axes[0].legend()
    axes[1].set_yscale("log")
    axes[1].axhline(1.0, color="k", lw=1)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([STAGE_LABELS[k] for k in STAGE_KEYS])
    axes[1].set_ylabel("speedup over " + progs[0] + " (x)")
    axes[1].set_title("Naive speedup over naive C")
    axes[1].legend()
    save(fig, out_dir, "01_naive_comparison.png", show)


def plot_cpu_threads(s, out_dir, show):
    h = stage_rows(s[s["group"] == "cpu_threads"])
    progs = [p for p in ["optimized_c", "optimized_c_cu"] if p in set(h["program"])]
    if not progs:
        print("skip thread plot: no data")
        return
    fig, axes = plt.subplots(2, len(progs), figsize=(6.5 * len(progs), 9), squeeze=False)
    for col, p in enumerate(progs):
        sub = h[h["program"] == p]
        threads = sorted(sub["threads"].dropna().unique())
        for k in STAGE_KEYS:
            rows = sub[sub["stage"] == k].sort_values("threads")
            med = rows["median"].values
            axes[0][col].errorbar(rows["threads"], med, yerr=[np.clip(med - rows["q1"].values, 0, None), np.clip(rows["q3"].values - med, 0, None)], marker="o", capsize=3, label=STAGE_LABELS[k], color=STAGE_COLORS[k])
            axes[1][col].plot(rows["threads"], med[0] / med, marker="o", label=STAGE_LABELS[k], color=STAGE_COLORS[k])
        axes[1][col].plot(threads, np.array(threads) / threads[0], "k--", label="ideal")
        for r in range(2):
            axes[r][col].set_xticks(threads)
            axes[r][col].set_xticklabels([str(int(t)) for t in threads])
            axes[r][col].set_xlabel("OMP_NUM_THREADS")
        axes[0][col].set_ylim(bottom=0)
        axes[1][col].set_ylim(bottom=0)
        axes[0][col].set_ylabel("median time (s)")
        axes[0][col].set_title(p + ": time vs threads")
        axes[1][col].set_ylabel("speedup over %d thread(s)" % threads[0])
        axes[1][col].set_title(p + ": scaling")
        axes[0][col].legend(fontsize=8, loc="upper right")
        axes[1][col].legend(fontsize=8, loc="upper left")
    save(fig, out_dir, "02_cpu_thread_scaling.png", show)

    fig, axes = plt.subplots(len(progs), len(STAGE_KEYS), figsize=(3.4 * len(STAGE_KEYS), 3.4 * len(progs)), squeeze=False)
    for row_i, p in enumerate(progs):
        sub = h[h["program"] == p]
        threads = sorted(sub["threads"].dropna().unique())
        for col_i, k in enumerate(STAGE_KEYS):
            rows = sub[sub["stage"] == k].sort_values("threads")
            med = rows["median"].values
            ax = axes[row_i][col_i]
            ax.errorbar(rows["threads"], med, yerr=[np.clip(med - rows["q1"].values, 0, None), np.clip(rows["q3"].values - med, 0, None)], marker="o", capsize=3, color=STAGE_COLORS[k])
            ax.set_xticks(threads)
            ax.set_xticklabels([str(int(t)) for t in threads], fontsize=7)
            ax.set_ylim(bottom=0)
            ax.set_title("%s: %s" % (p, STAGE_LABELS[k]), fontsize=8)
            ax.set_xlabel("OMP_NUM_THREADS", fontsize=8)
            ax.set_ylabel("median time (s)", fontsize=8)
    save(fig, out_dir, "02b_cpu_thread_scaling_per_stage.png", show)


def plot_cpu_tiling(s, out_dir, show):
    h = stage_rows(s[s["group"] == "cpu_tiling"])
    if h.empty:
        print("skip tiling plot: no data")
        return
    threads = sorted(h["threads"].dropna().unique())
    stages = ["blur3", "blur1", "sobel"]
    fig, axes = plt.subplots(len(threads), 1, figsize=(13, 4.2 * len(threads)), squeeze=False)
    for i, t in enumerate(threads):
        sub = h[h["threads"] == t]
        cfgs = sub.drop_duplicates("config_id").copy()
        cfgs["order"] = np.where(cfgs["use_tiling"] == 0, -1, cfgs["tile_w"].clip(upper=99999) * 1000 + cfgs["tile_h"])
        cfgs = cfgs.sort_values("order")
        untiled = cfgs[cfgs["use_tiling"] == 0]
        if untiled.empty:
            continue
        base = series_for(sub, untiled["config_id"].iloc[0])
        x = np.arange(len(cfgs))
        width = 0.8 / len(stages)
        for j, k in enumerate(stages):
            vals = []
            lo = []
            hi = []
            for cid in cfgs["config_id"]:
                r = series_for(sub, cid).loc[k]
                vals.append(r["median"] / base.loc[k, "median"])
                lo.append(max(r["median"] - r["q1"], 0) / base.loc[k, "median"])
                hi.append(max(r["q3"] - r["median"], 0) / base.loc[k, "median"])
            axes[i][0].bar(x + (j - 1) * width, vals, width, yerr=[lo, hi], capsize=2, label=STAGE_LABELS[k], color=STAGE_COLORS[k])
        axes[i][0].axhline(1.0, color="k", lw=1)
        axes[i][0].set_xticks(x)
        axes[i][0].set_xticklabels([tile_label(r) for _, r in cfgs.iterrows()], fontsize=8)
        axes[i][0].set_ylabel("time relative to untiled (1.0 = same)")
        axes[i][0].set_title("optimized_c tiling sweep, %d thread(s): below 1.0 = tiling faster" % t)
        low = min(0.9, min(p.get_height() for p in axes[i][0].patches) - 0.05)
        high = max(1.1, max(p.get_height() for p in axes[i][0].patches) + 0.1)
        axes[i][0].set_ylim(low, high)
        axes[i][0].legend(ncol=3, loc="upper right")
    save(fig, out_dir, "03_cpu_tiling.png", show)


def heatmap_grid(s, metric, title, name, out_dir, show):
    sub = s[(s["group"] == "cuda") & (s["metric"] == metric)]
    if sub.empty:
        print("skip", name, ": no data")
        return
    bxs = sorted(sub["block_x"].unique())
    bys = sorted(sub["block_y"].unique())
    tilings = sorted(sub["use_tiling"].unique())
    coars = sorted(sub["coarsen"].unique())
    vmin = sub["median"].min() * 1000
    vmax = sub["median"].max() * 1000
    best = sub.loc[sub["median"].idxmin()]
    fig, axes = plt.subplots(len(tilings), len(coars), figsize=(3.3 * len(coars) + 1.2, 3.0 * len(tilings) + 0.8), squeeze=False)
    cmap = plt.get_cmap("viridis_r").copy()
    cmap.set_bad("#dddddd")
    image = None
    for r, t in enumerate(tilings):
        for c, co in enumerate(coars):
            ax = axes[r][c]
            m = np.full((len(bys), len(bxs)), np.nan)
            for _, row in sub[(sub["use_tiling"] == t) & (sub["coarsen"] == co)].iterrows():
                m[bys.index(row["block_y"]), bxs.index(row["block_x"])] = row["median"] * 1000
            image = ax.imshow(np.ma.masked_invalid(m), origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
            for iy in range(len(bys)):
                for ix in range(len(bxs)):
                    v = m[iy, ix]
                    if np.isnan(v):
                        ax.text(ix, iy, "-", ha="center", va="center", fontsize=7, color="#888888")
                    else:
                        ax.text(ix, iy, ("%.1f" % v) if v >= 10 else ("%.2f" % v), ha="center", va="center", fontsize=6.5, color="white" if (v - vmin) / max(vmax - vmin, 1e-12) < 0.55 else "black")
            if best["use_tiling"] == t and best["coarsen"] == co:
                ax.add_patch(plt.Rectangle((bxs.index(best["block_x"]) - 0.5, bys.index(best["block_y"]) - 0.5), 1, 1, fill=False, ec="red", lw=2))
            ax.set_xticks(range(len(bxs)))
            ax.set_xticklabels([str(int(b)) for b in bxs], fontsize=7)
            ax.set_yticks(range(len(bys)))
            ax.set_yticklabels([str(int(b)) for b in bys], fontsize=7)
            ax.grid(False)
            ax.set_title("%s, coarsen %d" % ("tiled" if t == 1 else "untiled", co), fontsize=8)
            if r == len(tilings) - 1:
                ax.set_xlabel("block_x")
            if c == 0:
                ax.set_ylabel("block_y")
    fig.suptitle(title + " (ms, median; red box = fastest; '-' = not run or failed)")
    fig.colorbar(image, ax=axes.ravel().tolist(), label="ms", shrink=0.8)
    path = out_dir / name
    fig.savefig(path, bbox_inches="tight")
    print("wrote", path)
    if not show:
        plt.close(fig)


def plot_cuda_params(s, out_dir, show):
    cuda = s[s["group"] == "cuda"]
    if cuda.empty:
        print("skip cuda parameter plot: no data")
        return
    panels = [("blur3", "3-channel blur kernel"), ("blur1", "1-channel blur kernel"), ("sobel", "Sobel kernel"), ("resize", "Resize kernel (no tiling variant)")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (k, title) in zip(axes.ravel(), panels):
        sub = cuda[cuda["metric"] == KERNEL_METRICS[k]]
        if sub.empty:
            continue
        if k == "resize":
            groups = [("all configs", sub)]
        else:
            groups = [("untiled", sub[sub["use_tiling"] == 0]), ("tiled", sub[sub["use_tiling"] == 1])]
        for (label, g), color in zip(groups, ["#1f77b4", "#d62728"]):
            if g.empty:
                continue
            stats = g.groupby("coarsen")["median"].agg(["min", "median", "max"]) * 1000
            ax.plot(stats.index, stats["min"], marker="o", color=color, label=label + ": best block shape")
            ax.plot(stats.index, stats["median"], marker="s", ls="--", color=color, alpha=0.7, label=label + ": median over block shapes")
            ax.fill_between(stats.index, stats["min"], stats["max"], color=color, alpha=0.12)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(sub["coarsen"].unique()))
        ax.set_xticklabels([str(int(c)) for c in sorted(sub["coarsen"].unique())])
        ax.set_xlabel("thread coarsening factor")
        ax.set_ylabel("kernel time (ms)")
        ax.set_title(title + " (band = best to worst block shape)")
        ax.legend(fontsize=7)
    save(fig, out_dir, "05_cuda_tiling_and_coarsening.png", show)


def plot_cuda_top(s, out_dir, show):
    h = stage_rows(s[s["group"] == "cuda"])
    if h.empty:
        print("skip top configs: no data")
        return
    t = stage_totals(h)
    meta = s[s["group"] == "cuda"].drop_duplicates("config_id").set_index("config_id")
    top = t.sort_values("total").head(15)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    y = np.arange(len(top))
    left = np.zeros(len(top))
    for k in STAGE_KEYS:
        axes[0].barh(y, top[k].values * 1000, left=left, label=STAGE_LABELS[k], color=STAGE_COLORS[k])
        left += top[k].values * 1000
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([cuda_label(meta.loc[c]) for c in top.index], fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("sum of the 5 stage times (ms), median")
    axes[0].set_title("15 fastest CUDA configs, end to end (includes transfers)")
    axes[0].legend(fontsize=8, loc="lower right")
    kern = s[(s["group"] == "cuda") & (s["metric"] == KERNEL_METRICS["blur3"])].sort_values("median").head(15)
    axes[1].barh(np.arange(len(kern)), kern["median"].values * 1000, color=PROGRAM_COLORS["optimized_cuda"], xerr=[np.clip(kern["median"].values - kern["q1"].values, 0, None) * 1000, np.clip(kern["q3"].values - kern["median"].values, 0, None) * 1000], capsize=2)
    axes[1].set_yticks(np.arange(len(kern)))
    axes[1].set_yticklabels([cuda_label(r) for _, r in kern.iterrows()], fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("3-channel blur kernel time (ms), median; bars = IQR")
    axes[1].set_title("15 fastest CUDA configs, 3-channel blur kernel only")
    save(fig, out_dir, "06_cuda_top_configs.png", show)


def classify(metric):
    if metric.startswith("Allocating"):
        phase = "alloc"
    elif metric.startswith("Copying") and "from CPU to GPU" in metric:
        phase = "h2d"
    elif metric.startswith("Copying") and "from GPU to CPU" in metric:
        phase = "d2h"
    elif metric.startswith("Running"):
        phase = "kernel"
    elif metric.startswith("Freeing"):
        phase = "free"
    else:
        return None, None
    m = re.search(r"\((.*)\)$", metric)
    suffix = m.group(1) if m else ""
    stage = {"3 channel blur": "blur3", "1 channel blur": "blur1", "3 channel resize": "resize", "sobel": "sobel"}.get(suffix, "gray")
    return stage, phase


def plot_cuda_breakdown(s, out_dir, show):
    cuda = s[s["group"] == "cuda"]
    h = stage_rows(cuda)
    cid = best_config(h)
    if cid is None:
        print("skip breakdown: no data")
        return
    sub = cuda[cuda["config_id"] == cid]
    table = pd.DataFrame(0.0, index=STAGE_KEYS, columns=["alloc", "h2d", "kernel", "d2h", "free"])
    for _, row in sub.iterrows():
        stage, phase = classify(row["metric"])
        if stage is not None:
            table.loc[stage, phase] += row["median"]
    totals = series_for(h, cid)["median"]
    table["other"] = (totals.values - table.sum(axis=1).values).clip(min=0)
    meta = sub.iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, scale, ylabel in [(axes[0], 1000.0, "median time (ms)"), (axes[1], None, "share of stage time (%)")]:
        bottom = np.zeros(len(STAGE_KEYS))
        for phase in ["alloc", "h2d", "kernel", "d2h", "free", "other"]:
            vals = table[phase].values * 1000.0 if scale else table[phase].values / totals.values * 100.0
            ax.bar(range(len(STAGE_KEYS)), vals, bottom=bottom, label=PHASE_LABELS[phase], color=PHASE_COLORS[phase])
            bottom += vals
        ax.set_xticks(range(len(STAGE_KEYS)))
        ax.set_xticklabels([STAGE_LABELS[k] for k in STAGE_KEYS])
        ax.set_ylabel(ylabel)
    axes[0].set_title("Where the time goes, best CUDA config (%s)" % cuda_label(meta))
    axes[1].set_title("Same, as percentage")
    axes[0].legend(fontsize=8)
    save(fig, out_dir, "07_cuda_time_breakdown.png", show)


PROGRAM_ORDER = ["naive_c", "naive_c_cu", "naive_cuda", "optimized_c", "optimized_c_cu", "optimized_cuda"]
PROGRAM_GROUPS = {
    "naive_c": ["naive"],
    "naive_c_cu": ["naive"],
    "naive_cuda": ["naive"],
    "optimized_c": ["cpu_threads", "cpu_tiling"],
    "optimized_c_cu": ["cpu_threads"],
    "optimized_cuda": ["cuda"],
}


def describe_config(row):
    p = row["program"]
    if p in ("optimized_c", "optimized_c_cu"):
        text = "%d thr" % row["threads"]
        if p == "optimized_c" and row["use_tiling"] == 1:
            text += ", row tiles" if row["tile_w"] >= 100000 else ", tile %dx%d" % (row["tile_w"], row["tile_h"])
        return text
    if p == "optimized_cuda":
        return cuda_label(row)
    return ""


def select_best(s, mode):
    h = stage_rows(s)
    meta = s.drop_duplicates("config_id").set_index("config_id")
    rows = []
    for p in PROGRAM_ORDER:
        sub = h[(h["program"] == p) & (h["group"].isin(PROGRAM_GROUPS[p]))]
        if sub.empty:
            continue
        chosen = {}
        if mode == "total":
            t = stage_totals(sub)
            if t.empty:
                continue
            for k in STAGE_KEYS:
                chosen[k] = t["total"].idxmin()
        else:
            for k in STAGE_KEYS:
                ks = sub[sub["stage"] == k]
                if ks.empty:
                    chosen = None
                    break
                chosen[k] = ks.loc[ks["median"].idxmin(), "config_id"]
            if chosen is None:
                continue
        for k in STAGE_KEYS:
            r = sub[(sub["config_id"] == chosen[k]) & (sub["stage"] == k)].iloc[0]
            rows.append({"program": p, "stage": k, "config_id": chosen[k], "config": describe_config(meta.loc[chosen[k]]), "median": r["median"], "mean": r["mean"], "q1": r["q1"], "q3": r["q3"], "n": r["n"]})
    return pd.DataFrame(rows)


def fmt_time(v):
    if v >= 10:
        return "%.1f s" % v
    if v >= 1:
        return "%.2f s" % v
    ms = v * 1000
    if ms >= 10:
        return "%.0f ms" % ms
    return "%.1f ms" % ms


def plot_all_programs(best, out_dir, show, mode):
    if best.empty:
        print("skip all-programs plot: no data")
        return
    panels = STAGE_KEYS + ["total"]
    titles = dict(STAGE_LABELS)
    titles["total"] = "Total (sum of the 5 stages)"
    note = "best config per stage" if mode == "stage" else "best config overall"
    for name, programs, log in [("09a_all_programs_time_log.png", PROGRAM_ORDER, True), ("09b_optimized_programs_time_linear.png", ["optimized_c", "optimized_c_cu", "optimized_cuda"], False)]:
        progs = [p for p in programs if p in set(best["program"])]
        if not progs:
            continue
        fig, axes = plt.subplots(2, 3, figsize=(16, 9))
        for ax, panel in zip(axes.ravel(), panels):
            vals = []
            lo = []
            hi = []
            for p in progs:
                rows = best[best["program"] == p].set_index("stage")
                if panel == "total":
                    vals.append(rows["median"].sum())
                    lo.append(0.0)
                    hi.append(0.0)
                else:
                    v = rows.loc[panel, "median"]
                    vals.append(v)
                    lo.append(max(v - rows.loc[panel, "q1"], 0))
                    hi.append(max(rows.loc[panel, "q3"] - v, 0))
            x = np.arange(len(progs))
            ax.bar(x, vals, yerr=[lo, hi], capsize=3, color=[PROGRAM_COLORS[p] for p in progs])
            for xi, v in zip(x, vals):
                ax.text(xi, v, fmt_time(v), ha="center", va="bottom", fontsize=8)
            if log:
                ax.set_yscale("log")
                ax.set_ylim(min(vals) * 0.5, max(vals) * 3)
                ax.set_ylabel("median time (log scale)")
            else:
                ax.set_ylim(0, max(vals) * 1.15)
                ax.set_ylabel("median time (s)")
            ax.set_xticks(x)
            ax.set_xticklabels(progs, rotation=30, ha="right", fontsize=8)
            ax.set_title(titles[panel])
        who = "All six programs" if len(progs) == len(PROGRAM_ORDER) else "%d of 6 programs (the others have no data)" % len(progs)
        fig.suptitle("%s (%s; bars = IQR)" % (who if log else "Optimized programs only, linear scale", note))
        save(fig, out_dir, name, show)


def plot_overall(s, best, out_dir, show):
    if best.empty or "naive_c" not in set(best["program"]):
        print("skip overall plot: needs naive_c and at least one more program")
        return
    progs = [p for p in PROGRAM_ORDER if p in set(best["program"])]
    medians = {p: best[best["program"] == p].set_index("stage").reindex(STAGE_KEYS)["median"].values for p in progs}
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    x = np.arange(len(STAGE_KEYS))
    width = 0.8 / len(progs)
    for i, p in enumerate(progs):
        ratio = medians["naive_c"] / medians[p]
        bars = axes[0].bar(x + (i - (len(progs) - 1) / 2) * width, ratio, width, label=p, color=PROGRAM_COLORS[p])
        for b, r in zip(bars, ratio):
            axes[0].text(b.get_x() + b.get_width() / 2, r, ("%.0fx" % r) if r >= 10 else ("%.1fx" % r), ha="center", va="bottom", fontsize=6.5, rotation=90)
    axes[0].set_yscale("log")
    axes[0].axhline(1.0, color="k", lw=1)
    axes[0].set_ylim(top=max(max(medians["naive_c"] / medians[p]) for p in progs) * 6)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([STAGE_LABELS[k] for k in STAGE_KEYS])
    axes[0].set_ylabel("speedup over naive_c (x), log scale")
    axes[0].set_title("Every program vs naive C (best config of each optimized program)")
    axes[0].legend(fontsize=7, loc="upper left", ncol=2)
    if "optimized_c" in medians and "optimized_cuda" in medians:
        end_to_end = medians["optimized_c"] / medians["optimized_cuda"]
        cuda_best = best[best["program"] == "optimized_cuda"].set_index("stage")
        kernel = []
        for i, k in enumerate(STAGE_KEYS):
            rows = s[(s["config_id"] == cuda_best.loc[k, "config_id"]) & (s["metric"] == KERNEL_METRICS.get(k, "none"))]
            kernel.append(medians["optimized_c"][i] / rows["median"].iloc[0] if not rows.empty else np.nan)
        kernel = np.array(kernel)
        w = 0.38
        for off, vals, label, color in [(-w / 2, end_to_end, "CUDA end to end (with transfers)", "#238b45"), (w / 2, kernel, "CUDA kernel only", "#a1d99b")]:
            bars = axes[1].bar(x + off, vals, w, label=label, color=color)
            for b, r in zip(bars, vals):
                if not np.isnan(r):
                    axes[1].text(b.get_x() + b.get_width() / 2, r, ("%.0fx" % r) if r >= 10 else ("%.2fx" % r), ha="center", va="bottom", fontsize=8)
        axes[1].set_yscale("log")
        axes[1].axhline(1.0, color="k", lw=1)
        axes[1].set_ylim(top=np.nanmax(np.concatenate([end_to_end, kernel])) * 3)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([STAGE_LABELS[k] for k in STAGE_KEYS])
        axes[1].set_ylabel("speedup over optimized_c (x), log scale")
        axes[1].set_title("CUDA vs optimized C (above 1.0 = CUDA faster)")
        axes[1].legend(fontsize=8)
    save(fig, out_dir, "08_overall_speedup.png", show)


def write_comparison_tables(best, out_dir):
    if best.empty:
        return
    best.to_csv(out_dir / "best_configs_per_stage.csv", index=False)
    print("wrote", out_dir / "best_configs_per_stage.csv")
    table = []
    base_total = None
    for p in PROGRAM_ORDER:
        rows = best[best["program"] == p].set_index("stage")
        if rows.empty:
            continue
        row = {"program": p}
        total = 0.0
        for k in STAGE_KEYS:
            row[k + "_s"] = rows.loc[k, "median"]
            row[k + "_config"] = rows.loc[k, "config"]
            total += rows.loc[k, "median"]
        row["total_s"] = total
        if p == "naive_c":
            base_total = total
        table.append(row)
    for row in table:
        row["speedup_vs_naive_c"] = base_total / row["total_s"] if base_total else np.nan
    df = pd.DataFrame(table)
    df.to_csv(out_dir / "comparison_table.csv", index=False)
    print("wrote", out_dir / "comparison_table.csv")
    show_cols = ["program"] + [k + "_s" for k in STAGE_KEYS] + ["total_s", "speedup_vs_naive_c"]
    print(df[show_cols].to_string(index=False, float_format=lambda v: "%.4f" % v))
    print()
    for _, row in df.iterrows():
        if row["program"].startswith("optimized"):
            print("%s chosen configs: " % row["program"] + "; ".join("%s=%s" % (k, row[k + "_config"]) for k in STAGE_KEYS))


def write_best_tables(s, out_dir):
    cuda = s[s["group"] == "cuda"]
    h = stage_rows(cuda)
    if h.empty:
        return
    t = stage_totals(h)
    meta = cuda.drop_duplicates("config_id").set_index("config_id")[PARAMS]
    out = t.join(meta).sort_values("total")
    out.to_csv(out_dir / "cuda_configs_ranked.csv")
    print("wrote", out_dir / "cuda_configs_ranked.csv")
    rows = []
    for k in STAGE_KEYS:
        r = t[k].idxmin()
        rows.append({"stage": k, "best_config": r, "median_s": t.loc[r, k]})
    for k, metric in KERNEL_METRICS.items():
        sub = cuda[cuda["metric"] == metric]
        if not sub.empty:
            r = sub.loc[sub["median"].idxmin()]
            rows.append({"stage": k + "_kernel_only", "best_config": r["config_id"], "median_s": r["median"]})
    pd.DataFrame(rows).to_csv(out_dir / "cuda_best_per_stage.csv", index=False)
    print("wrote", out_dir / "cuda_best_per_stage.csv")


def main():
    parser = argparse.ArgumentParser(description="Make graphs and tables from the benchmark summary.csv.")
    parser.add_argument("--results", default="results", help="folder holding summary.csv (default: results)")
    parser.add_argument("--show", action="store_true", help="also open the figures in windows")
    parser.add_argument("--best-by", choices=["stage", "total"], default="stage", help="how the best config of each optimized program is chosen: lowest median time for each stage separately (default), or one config with the lowest total time")
    args = parser.parse_args()
    results = Path(args.results)
    s = load_summary(results / "summary.csv")
    present = [p for p in PROGRAM_ORDER if p in set(s["program"])]
    missing = [p for p in PROGRAM_ORDER if p not in present]
    print("programs with data: " + ", ".join(present))
    if missing:
        print("WARNING: no data for: " + ", ".join(missing))
        print("         They were not run, or were skipped (for example, built without the Sobel stage).")
        print("         The graphs below only show the programs that have data.")
        skipped_file = results / "skipped_programs.csv"
        if skipped_file.exists():
            for _, r in pd.read_csv(skipped_file).iterrows():
                print("         skipped by the benchmark: %s -> %s" % (r["program"], r["reason"]))
    out_dir = results / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_naive(s, out_dir, args.show)
    plot_cpu_threads(s, out_dir, args.show)
    plot_cpu_tiling(s, out_dir, args.show)
    heatmap_grid(s, KERNEL_METRICS["blur3"], "CUDA 3-channel blur kernel time vs block shape", "04a_cuda_blur3_kernel_heatmap.png", out_dir, args.show)
    heatmap_grid(s, KERNEL_METRICS["blur1"], "CUDA 1-channel blur kernel time vs block shape", "04b_cuda_blur1_kernel_heatmap.png", out_dir, args.show)
    heatmap_grid(s, KERNEL_METRICS["sobel"], "CUDA Sobel kernel time vs block shape", "04c_cuda_sobel_kernel_heatmap.png", out_dir, args.show)
    plot_cuda_params(s, out_dir, args.show)
    plot_cuda_top(s, out_dir, args.show)
    plot_cuda_breakdown(s, out_dir, args.show)
    best = select_best(s, args.best_by)
    plot_all_programs(best, out_dir, args.show, args.best_by)
    plot_overall(s, best, out_dir, args.show)
    write_comparison_tables(best, out_dir)
    write_best_tables(s, out_dir)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()