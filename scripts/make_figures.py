#!/usr/bin/env python3
"""Generate every slide figure (SVG) and stats.json from results/formal2.

Usage: /usr/bin/python3 scripts/make_figures.py   (needs matplotlib and numpy)
"""

from collections import defaultdict
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "formal2"
OUT = DATA / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": ["Hiragino Sans GB", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "legend.frameon": False,
    "lines.linewidth": 1.4,
    "lines.markersize": 4.5,
    "axes.unicode_minus": False,
    "svg.fonttype": "path",
    "svg.hashsalt": "dram-free",
})
SSD, PCIE, GPU = "#0072B2", "#D55E00", "#009E73"
INK, GREY = "#222222", "#8a8a8a"
MODES = ["dram_cache", "sync_bulk", "sync_layerwise", "async_prefetch"]
MSTYLE = {
    "dram_cache": ("#6e6e6e", "s"),
    "sync_bulk": ("#E69F00", "^"),
    "sync_layerwise": ("#0072B2", "o"),
    "async_prefetch": ("#CC79A7", "D"),
}
rng = np.random.default_rng(0)
stats = {}


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=110)
    plt.close(fig)


def ci(xs, n_boot=5000):
    """Mean and 95% percentile-bootstrap interval; xs must be independent units."""
    xs = np.asarray(xs, float)
    means = rng.choice(xs, (n_boot, len(xs))).mean(axis=1)
    return float(xs.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def errs(cis):
    a = np.array(cis)
    return a[:, 0], np.vstack([a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]])


def panel(ax, text):
    ax.set_title(text, loc="left", pad=6)


def thm1(tv, tu, tc, n):
    return (tv + tu) / n + (n - 1) / n * (max(tv, tu, tc) - tc)


def flow(tv, tu, tc, n):
    """Three-stage flow-shop recurrence; returns (stage, start, duration) and makespan."""
    s, e, out = [tv / n, tu / n, tc / n], [0.0, 0.0, 0.0], []
    for _ in range(n):
        for j in range(3):
            start = max(e[j - 1] if j else 0.0, e[j])
            e[j] = start + s[j]
            out.append((j, start, s[j]))
    return out, e[2]


# ------------------------------------------------------------------ data
micro = json.loads((DATA / "microbench.json").read_text())
h2d = json.loads((DATA / "pcie_h2d.json").read_text())
e2e = {m: json.loads((DATA / f"e2e_{m}.json").read_text()) for m in MODES}
TU = float(np.median(h2d["times_ms"]))
stats["pcie"] = {
    "tu_median_ms": TU,
    "tu_mean_ms": float(np.mean(h2d["times_ms"])),
    "n": len(h2d["times_ms"]),
    "u_gb_s_from_median": h2d["bytes"] / 1e6 / TU,
}

runs = defaultdict(list)
for r in micro["runs"]:
    runs[(r["regime"][0], r["mode"], r["n"])].append(r)


def per_file(reg, mode, n):
    rs = sorted(runs[(reg, mode, n)], key=lambda r: r["replicate"])

    def get(key):
        return np.array([np.mean([t[key] for t in r["trials"]]) for r in rs])

    return {"delta": get("delta_ms"), "tv": get("ssd_io_ms"), "t0": get("t0_ms")}


NS = [1, 2, 4, 8, 12, 16, 24, 32, 43]
stats["micro"] = {}
for reg in "AB":
    rows = []
    for n in NS:
        f = per_file(reg, "sync_bulk" if n == 1 else "sync_layerwise", n)
        pred = np.array([thm1(v, TU, c, n) for v, c in zip(f["tv"], f["t0"])])
        rows.append({
            "n": n,
            "delta_files": f["delta"].tolist(),
            "tv_files": f["tv"].tolist(),
            "delta_ci": ci(f["delta"]),
            "delta_median": float(np.median(f["delta"])),
            "tv_median": float(np.median(f["tv"])),
            # Prediction at the typical (median) T_v, so outlier files do not shift it.
            "pred_median": float(np.median(pred)),
            "alpha_median": float(np.median(f["tv"] / f["t0"])),
            "bw_median_gb_s": float(0.441450496 / (np.median(f["tv"]) / 1e3)),
        })
    dram = per_file(reg, "dram_cache", 43)
    t0s = [t["t0_ms"] for k, v in runs.items() if k[0] == reg for r in v for t in r["trials"]]
    stats["micro"][reg] = {
        "rows": rows,
        "t0_ms": float(np.mean(t0s)),
        "dram_delta_ci": ci(dram["delta"]),
    }

# Slow trials: T_v more than 1.25x the median of the same (mode, n), both regimes pooled.
groups = defaultdict(list)
for r in micro["runs"]:
    if r["mode"] != "dram_cache":
        for t in r["trials"]:
            groups[(r["mode"], r["n"])].append(
                (t["ssd_io_ms"], r["position"], t["background_write_bytes"] or 0)
            )
slow = [
    x for v in groups.values() for x in v if x[0] > 1.25 * np.median([y[0] for y in v])
]
stats["slow"] = {
    "trials": len(slow),
    "total": sum(len(v) for v in groups.values()),
    "files": len({x[1] for x in slow}),
    "max_background_mb": max(
        (t["background_write_bytes"] or 0) / 1e6 for r in micro["runs"] for t in r["trials"]
    ),
}
# Exploratory: growth of the median T_v per extra segment, n = 4..43, both regimes pooled.
xs = np.array([n for n in NS if n >= 4], float)
ys = np.array([
    np.median(np.concatenate([per_file(g, "sync_layerwise", int(n))["tv"] for g in "AB"]))
    for n in xs
])
slope, intercept = np.polyfit(xs, ys, 1)
t0a = stats["micro"]["A"]["t0_ms"]
stats["tv_fit"] = {
    "slope_ms_per_segment": float(slope),
    "intercept_ms": float(intercept),
    "n_where_tv_equals_t0_A": float((t0a - intercept) / slope),
}

stats["e2e"] = {}
for m in MODES:
    stats["e2e"][m] = {}
    for name, case in e2e[m]["exp1"].items():
        ts = case["trials"]
        assert len(ts) == 10 and all(t["valid"] for t in ts)
        for t in ts:
            assert t["offload"]["computed_tokens"] == t["hbm"]["computed_tokens"] == case["new_tokens"]
        loads = [t["offload"]["load_traces_rank0"][0] for t in ts]
        stats["e2e"][m][name] = {
            "C": case["new_tokens"],
            "H": case["prefix_tokens"],
            "delta": ci([t["delta_ms"] for t in ts]),
            "delta_median": float(np.median([t["delta_ms"] for t in ts])),
            "delta_max": max(t["delta_ms"] for t in ts),
            "t0": ci([t["hbm"]["ttft_ms"] for t in ts]),
            "hit": ci([t["offload"]["ttft_ms"] for t in ts]),
            "wait": ci([x["layer_wait_ms"] for x in loads]),
            "ssd_io": ci([x["ssd_io_ms"] for x in loads]),
        }
lw = stats["e2e"]["sync_layerwise"]
stats["e2e_alpha_layerwise"] = {k: v["ssd_io"][0] / v["t0"][0] for k, v in lw.items()}

stats["burst"] = {}
for m in MODES:
    rounds = e2e[m]["exp2_burst"]["rounds"]
    assert len(rounds) == 10 and all(r["valid"] for r in rounds)
    stats["burst"][m] = {
        "per_request": [ci([r["ttfts_ms"][i] for r in rounds]) for i in range(4)],
        "mean": ci([r["mean_ttft_ms"] for r in rounds]),
        "max": ci([r["max_ttft_ms"] for r in rounds]),
        "wall": ci([r["burst_wall_ms"] for r in rounds]),
    }
# Bytes read per burst: 4 requests x (6 attention + 3 Mamba blocks) x 2 ranks.
burst_gb = 4 * 9 * 2 * 25690112 / 1e9
seq_bw = stats["micro"]["A"]["rows"][0]["bw_median_gb_s"]
stats["rho"] = {
    "burst_read_gb": burst_gb,
    "v_gb_s": seq_bw,
    "rho_read": {
        m: burst_gb / (stats["burst"][m]["wall"][0] / 1e3) / seq_bw for m in MODES[1:]
    },
}

# ------------------------------------------------------------------ theory figures
fig, ax = plt.subplots(figsize=(7.4, 1.65))
ax.set(xlim=(0, 100), ylim=(0, 22))
ax.axis("off")
for x, w, a, b, c in [
    (1, 22, "NVMe SSD", "持久化 KV 池", SSD),
    (38, 24, "固定内存环形缓冲", "3 槽，用后即复用", INK),
    (77, 22, "GPU 显存与计算", "逐段前向计算", GPU),
]:
    ax.add_patch(Rectangle((x, 4), w, 13, fill=False, ec=c, lw=1.2))
    ax.text(x + w / 2, 12.2, a, ha="center", va="center", fontsize=10)
    ax.text(x + w / 2, 7.6, b, ha="center", va="center", fontsize=8, color="#555555")
for x1, x2, t, c in [
    (23, 38, "工序 1：读取\n带宽 $v$", SSD),
    (62, 77, "工序 2：DMA\n带宽 $u$", PCIE),
]:
    ax.add_patch(FancyArrowPatch((x1, 10.5), (x2, 10.5), arrowstyle="-|>", mutation_scale=11, color=c, lw=1.3))
    ax.text((x1 + x2) / 2, 12, t, ha="center", va="bottom", fontsize=8.5)
save(fig, "fig01_pipeline")

fig, ax = plt.subplots(figsize=(4.3, 2.9))
ax.add_patch(Rectangle((0, 0), 6, 4, fc="#cfe8df", ec=GPU, lw=1))
ax.add_patch(Polygon([(6, 0), (6, 4), (9, 0)], fc="#8fcbb5", ec=GPU, lw=1))
ax.text(3, 2, "$C \\times H$\n对历史前缀", ha="center", va="center")
ax.text(6.95, 1.0, "$C^2/2$", ha="center", va="center")
ax.text(7.3, 3.1, "对已有的新 token", ha="left", fontsize=9)
ax.set(xlim=(-0.1, 10.8), ylim=(0, 4.2), xticks=[3, 7.5], yticks=[0, 4],
       xlabel="被关注的 token", ylabel="新 token 序号")
ax.set_xticklabels(["历史前缀 $H$", "新 token $C$"])
ax.set_yticklabels(["$C$", "1"])
save(fig, "fig02_compute")

fig, ax = plt.subplots(figsize=(4.8, 2.5))
for j, (c, nm) in enumerate([(SSD, "SSD"), (PCIE, "PCIe"), (GPU, "GPU")]):
    y = 2 - j
    ax.text(-0.75, y, nm, ha="right", va="center")
    for i in range(5):
        if i < 4:
            on = j == 2
            ax.annotate("", (i + 0.8, y), (i + 0.2, y),
                        arrowprops=dict(arrowstyle="-|>", color=INK if on else "#b8b8b8", lw=2.2 if on else 0.8))
        if j < 2:
            on = i == 0
            ax.annotate("", (i, y - 0.75), (i, y - 0.25),
                        arrowprops=dict(arrowstyle="-|>", color=INK if on else "#b8b8b8", lw=2.2 if on else 0.8))
        ax.plot(i, y, "o", ms=17, mfc="white", mec=c, mew=1.4)
        ax.text(i, y, f"{j + 1},{i + 1}", ha="center", va="center", fontsize=8)
ax.set(xlim=(-1.5, 4.5), ylim=(-0.5, 2.5))
ax.axis("off")
save(fig, "fig03_longest_path")

rowsA = {r["n"]: r for r in stats["micro"]["A"]["rows"]}
fig, axes = plt.subplots(2, 1, figsize=(6.6, 3.1), sharex=True)
stats["gantt"] = {}
for ax, n, tag in zip(axes, [1, 8], "ab"):
    items, total = flow(rowsA[n]["tv_median"], TU, t0a, n)
    for j, st, d in items:
        ax.barh(2 - j, d, left=st, height=0.62, color=[SSD, PCIE, GPU][j], ec="white", lw=0.7)
    ax.axvline(t0a, color=GREY, lw=0.9, ls=(0, (4, 3)))
    ax.axvline(total, color=INK, lw=0.9)
    ax.annotate("", (t0a, -0.72), (total, -0.72), arrowprops=dict(arrowstyle="<->", lw=0.8))
    ax.text(total + 2, -0.72, f"$\\Delta$ = {total - t0a:.1f} ms", va="center", fontsize=9)
    ax.set(yticks=[2, 1, 0], ylim=(-1.1, 2.6), xlim=(0, 275))
    ax.set_yticklabels(["SSD", "PCIe", "GPU"])
    panel(ax, f"({tag}) $n={n}$")
    stats["gantt"][n] = total - t0a
axes[0].text(t0a - 2, 2.2, "$T_0$", ha="right", fontsize=9)
axes[1].set_xlabel("时间（ms）")
fig.tight_layout(h_pad=0.5)
save(fig, "fig04_gantt")

fig, ax = plt.subplots(figsize=(4.7, 3.1))
n = np.arange(1, 65)
for a, ls, c in [(0.6, "-", "#7fb4d6"), (1.0, "--", SSD), (1.4, "-.", "#003a5c")]:
    ax.plot(n, [thm1(a, 0.05, 1, k) for k in n], ls=ls, color=c, label=f"$\\alpha={a:.1f}$")
ax.axhline(0.4, color=GREY, lw=0.8, ls=":")
ax.text(64, 0.385, "$\\alpha=1.4$ 的下限 0.4", fontsize=8.5, va="top", ha="right")
ax.set_xscale("log", base=2)
ax.set(xticks=[1, 2, 4, 8, 16, 32, 64], ylim=(0, 1.55), xlabel="分段数 $n$", ylabel="$\\Delta(n)/T_0$")
ax.set_xticklabels([1, 2, 4, 8, 16, 32, 64])
ax.legend()
save(fig, "fig05_theorem1")

fig, ax = plt.subplots(figsize=(4.7, 3.0))
w = np.linspace(0, 90, 400)
for k, ls, c in [(1, "--", MSTYLE["sync_bulk"][0]), (8, "-", SSD)]:
    d = stats["gantt"][k]
    ax.plot(w, np.maximum(d - w, 0), ls=ls, color=c, label=f"$n={k}$，$\\Delta(n)$ = {d:.1f} ms")
ax.set(xlabel="提前量 $W$（ms）", ylabel="$\\Delta(n,W)$（ms）", ylim=(-1, 85), xlim=(0, 90))
ax.legend()
save(fig, "fig06_theorem2")

PARAMS = [("吸收写法", 0.41e-9, "-", SSD), ("不吸收写法", 0.125e-9, "--", PCIE)]
B, V, A_TOK = 27648.0, 13.6e9, 8e-6
fig, ax = plt.subplots(figsize=(4.9, 3.2))
H = np.linspace(0, 400e3, 400)
for nm, c, ls, col in PARAMS:
    hs, cinf = A_TOK / c, B / (c * V)
    ax.plot(H / 1e3, (np.sqrt((H + hs) ** 2 + 2 * cinf * H) - (H + hs)) / 1e3, ls=ls, color=col, label=nm)
    ax.axhline(cinf / 1e3, color=col, lw=0.8, ls=":")
    ax.text(398, cinf / 1e3 + 0.2, f"$C_\\infty$ = {cinf / 1e3:.1f}K", ha="right", va="bottom", fontsize=8.5)
ax.plot(136, 6, "*", ms=11, color=INK)
ax.text(143, 6.2, "典型请求 (136K, 6K)", fontsize=8.5, va="bottom")
ax.set(xlabel="复用前缀长度 $H$（K token）", ylabel="$C_{\\min}$（K token）", ylim=(0, 18.5), xlim=(0, 400))
ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88))
save(fig, "fig07_cmin")

fig, ax = plt.subplots(figsize=(4.7, 3.0))
P = 142e3
h = np.linspace(0.8, 0.98, 300)
for nm, c, ls, col in PARAMS:
    hs, cinf = A_TOK / c, B / (c * V)
    C, HH = (1 - h) * P, h * P
    ax.plot(h * 100, cinf / C * HH / (HH + hs + C / 2), ls=ls, color=col, label=nm)
ax.axhline(1, color=INK, lw=0.8)
ax.text(80.3, 1.05, "$\\alpha=1$", fontsize=9, va="bottom")
ax.set(xlabel="前缀命中率 $h$（%）", ylabel="$\\alpha$", ylim=(0, 4), xlim=(80, 98))
ax.legend(loc="upper left")
save(fig, "fig08_hitrate")

fig, ax = plt.subplots(figsize=(4.7, 3.0))
k = np.arange(1, 51)
a, b, tau = 0.5, 0.05, 0.02
d = [a / i + tau + b / i + 1 / i + (i - 1) * max(a / i + tau, b / i, 1 / i) - 1 for i in k]
ax.plot(k, d, color=SSD)
ax.axvline(25, color=INK, lw=0.9, ls="--")
ax.text(25.8, 0.52, "$n_{\\max}=25$", fontsize=9)
ax.set(xlabel="分段数 $n$", ylabel="$\\Delta/T_0$", ylim=(0, 0.6), xlim=(0, 50))
save(fig, "fig09_nmax")

fig, ax = plt.subplots(figsize=(4.7, 3.0))
r = np.linspace(0, 0.93, 300)
ax.plot(r, 1 + r / (1 - r), color=SSD)
ax.axvspan(0.19, 0.61, color=GPU, alpha=0.13, lw=0)
ax.text(0.40, 11, "理论估算区间\n0.19–0.61", ha="center", va="center", fontsize=8.5)
ax.axvline(1, color=INK, lw=0.9)
ax.set(xlabel="SSD 利用率 $\\rho$", ylabel="$E[S]/s$", ylim=(0, 13), xlim=(0, 1.02))
save(fig, "fig10_kingman")

fig, ax = plt.subplots(figsize=(4.6, 2.7))
ax.add_patch(Rectangle((3, 4.6), 3.4, 3.8, fc=PCIE, alpha=0.25, lw=0))
ax.plot([0, 3, 3, 6.4, 6.4, 10], [2.2, 2.2, 8.4, 8.4, 2.2, 2.2], color=PCIE)
ax.axhline(4.6, color=SSD, ls="--")
ax.text(9.9, 4.75, "剩余写能力 $c_w$", ha="right", va="bottom", fontsize=9)
ax.text(4.7, 6.5, "$(k_p-c_w)\\,\\theta$", ha="center", va="center")
ax.text(2.85, 8.4, "$k_p$", ha="right", va="center")
ax.annotate("", (3, 9.1), (6.4, 9.1), arrowprops=dict(arrowstyle="<->", lw=0.8))
ax.text(4.7, 9.25, "$\\theta$", ha="center", va="bottom")
ax.set(xticks=[], yticks=[], xlabel="时间", ylabel="写入速率", xlim=(0, 10), ylim=(0, 10.2))
save(fig, "fig11_writebuffer")


# ------------------------------------------------------------------ experiment figures
def micro_delta(ax, reg):
    rows = stats["micro"][reg]["rows"]
    for row in rows:
        ax.plot([row["n"]] * 5, row["delta_files"], "o", ms=3.4, mfc="none", mec=GREY, mew=0.8,
                label="单个文件（4 轮平均）" if row["n"] == 1 else None, zorder=2)
    ax.plot(NS, [r["pred_median"] for r in rows], "--", color=PCIE, label="定理 1（代入实测 $T_v,T_u,T_0$）", zorder=3)
    ax.plot(NS, [r["delta_median"] for r in rows], "-o", color=SSD, label="实测，5 个文件的中位数", zorder=4)
    ax.set_xscale("log", base=2)
    ax.set(xticks=NS, xlabel="分段数 $n$", ylabel="额外延迟 $\\Delta$（ms）")
    ax.set_xticklabels(NS)
    ax.minorticks_off()


fig, ax = plt.subplots(figsize=(5.2, 3.4))
micro_delta(ax, "A")
ax.set_yscale("log")
ax.set(yticks=[2, 5, 10, 20, 50, 100], ylim=(2, 110))
ax.set_yticklabels([2, 5, 10, 20, 50, 100])
ax.minorticks_off()
ax.legend(loc="upper center", bbox_to_anchor=(0.62, 1.04))
save(fig, "fig12_micro_A")

fig, ax = plt.subplots(figsize=(5.2, 3.4))
micro_delta(ax, "B")
ax.set(ylim=(0, 235))
ax.legend(loc="upper left")
save(fig, "fig13_micro_B")

fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
for ax, reg, tag in zip(axes, "AB", "ab"):
    rows = stats["micro"][reg]["rows"]
    for row in rows:
        ax.plot([row["n"]] * 5, row["tv_files"], "o", ms=3.6, mfc="none", mec=GREY, mew=0.9,
                label="单个文件" if row["n"] == 1 else None)
    ax.plot(NS, [r["tv_median"] for r in rows], "-o", color=SSD, label="中位数")
    ax.set_xscale("log", base=2)
    ax.set(xticks=NS, xlabel="分段数 $n$", ylim=(40, 230))
    ax.set_xticklabels(NS)
    ax.minorticks_off()
    panel(ax, f"({tag}) $T_0\\approx{stats['micro'][reg]['t0_ms']:.0f}$ ms")
axes[0].set_ylabel("SSD 读取时间 $T_v$（ms）")
axes[0].legend(loc="upper left")
fig.tight_layout()
save(fig, "fig14_tv")

H8 = [c for c in e2e["dram_cache"]["exp1"] if c.startswith("H8_")]
CS = [stats["e2e"]["dram_cache"][c]["C"] for c in H8]
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.25))
for i, m in enumerate(MODES):
    col, mk = MSTYLE[m]
    y, e = errs([stats["e2e"][m][c]["delta"] for c in H8])
    x = np.array(CS) * (1 + 0.035 * (i - 1.5))  # small offset so error bars stay readable
    axes[0].errorbar(x, y, yerr=e, fmt="-" + mk, color=col, capsize=2, lw=1.1, label=m)
axes[0].axhline(0, color=INK, lw=0.7)
axes[0].set(ylabel="配对额外延迟 $\\Delta$（ms）", ylim=(-12, 215))
axes[0].legend(ncol=2, loc="upper left", columnspacing=1.0)
panel(axes[0], "(a) 相对显存命中的 $\\Delta$")
y, e = errs([lw[c]["t0"] for c in H8])
axes[1].errorbar(CS, y, yerr=e, fmt="-o", color=GPU, capsize=2, label="$T_0$（显存命中 TTFT）")
y, e = errs([lw[c]["ssd_io"] for c in H8])
axes[1].errorbar(CS, y, yerr=e, fmt="--s", color=SSD, capsize=2, label="SSD 读取时间（流水线部分）")
axes[1].set(ylabel="时间（ms）", ylim=(0, 520))
axes[1].legend(loc="upper left")
panel(axes[1], "(b) sync_layerwise 的计算与读取时间")
for ax in axes:
    ax.set_xscale("log", base=2)
    ax.set(xticks=CS, xlabel="实际重算 token 数 $C$")
    ax.set_xticklabels(CS, rotation=40)
    ax.minorticks_off()
fig.tight_layout()
save(fig, "fig15_e2e_c")

fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
for ax, key, ylabel, tag in [
    (axes[0], "delta", "配对额外延迟 $\\Delta$（ms）", "(a) 额外延迟"),
    (axes[1], "wait", "GPU 层等待时间（ms）", "(b) layer_wait"),
]:
    for i, m in enumerate(MODES):
        col, mk = MSTYLE[m]
        y, e = errs([stats["e2e"][m][c][key] for c in ("H8_C1024", "H14_C1024")])
        bars = ax.bar(np.arange(2) + (i - 1.5) * 0.2, y, 0.19, yerr=e, color=col, capsize=2,
                      error_kw=dict(lw=0.8), label=m)
        ax.bar_label(bars, labels=[f"{v:.1f}" if v < 10 else f"{v:.0f}" for v in y], fontsize=7.5, padding=2)
    ax.set(xticks=[0, 1], ylabel=ylabel)
    ax.set_xticklabels(["$H$ = 12,544", "$H$ = 21,952"])
    panel(ax, tag)
axes[0].set_ylim(-12, 275)
axes[0].axhline(0, color=INK, lw=0.7)
axes[0].legend(ncol=2, loc="upper left", columnspacing=1.0)
axes[1].set_ylim(0, 125)
fig.tight_layout()
save(fig, "fig16_e2e_h")

fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1), gridspec_kw=dict(width_ratios=[1, 1.15]))
for m in MODES:
    col, mk = MSTYLE[m]
    y, e = errs(stats["burst"][m]["per_request"])
    axes[0].errorbar([1, 2, 3, 4], y, yerr=e, fmt="-" + mk, color=col, capsize=2, lw=1.1, label=m)
axes[0].set(xticks=[1, 2, 3, 4], xlabel="请求到达顺序", ylabel="TTFT（ms）", ylim=(0, 1200))
axes[0].legend(loc="upper left")
panel(axes[0], "(a) 各请求的 TTFT")
for i, m in enumerate(MODES):
    col, mk = MSTYLE[m]
    y, e = errs([stats["burst"][m][key] for key in ("mean", "max", "wall")])
    axes[1].bar(np.arange(3) + (i - 1.5) * 0.2, y, 0.19, yerr=e, color=col, capsize=2,
                error_kw=dict(lw=0.8))
axes[1].set(xticks=[0, 1, 2], ylim=(0, 1550), ylabel="时间（ms）")
axes[1].set_xticklabels(["平均 TTFT", "最大 TTFT", "总耗时"])
panel(axes[1], "(b) 汇总指标")
fig.tight_layout()
save(fig, "fig17_burst")

(DATA / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), "utf-8")
print("figures:", len(list(OUT.glob("*.svg"))))
