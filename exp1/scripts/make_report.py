"""Build reports/results.md + figures from all eval jsonl files. Every comparison uses matched (seed, task, init) sets."""
import os, sys, json
sys.path.insert(0, os.path.expandvars("$REPO/exp1/scripts")); sys.path.insert(0, os.path.expandvars("$REPO/exp1"))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from analyze import (load, paired, paired_cond, sr_on, keyset, md_table, fmt_sr, fmt_d, erasure_analysis, diagnosis,
                     ND_TASKS, OUTD, REP)
from src.scene import NEEDED, ALL_OBJ

PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, MUTED, GRID = "#1f2328", "#59636e", "#d8dee4"
FIG = os.path.join(REP, "fig"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})

rows = load()
types_all = sorted(set(r["type"] for r in rows))
out = []
W = out.append


def tasks_for(c):
    return ND_TASKS if c.startswith("nd") else None


def has(ty, c, erase="none"):
    return any(r["type"] == ty and r["cond"] == c and r["erase"] == erase for r in rows)


def pc(x):
    return "-" if x is None else f"{x['diff']:+.1f} [{x['lo']:+.0f},{x['hi']:+.0f}]" + (" *" if x["p"] < 0.05 else "") + f" (n={x['n']})"


def srs(x):
    return "-" if x is None else f"{x['sr']:.1f} [{x['lo']:.0f},{x['hi']:.0f}] (n={x['n']})"


W("# EXP1 结果\n")
W("所有数字都是成功率（%），方括号是 95% 区间：单个成功率用 Wilson 区间，差值用配对 bootstrap（按 (seed, task, init) 重抽，5000 次），* 表示 p<0.05。"
  "**每个比较只用两边都有的 (seed, task, init)**（匹配子集），所以同一个策略在不同表里的成功率会略有不同。"
  "nd 条件只在有相关可移动物体的 8 个任务上（任务 0、7 除外），nd 与 std 的比较也只用这 8 个任务。\n")
W(f"共 {len(rows)} 个有效 episode（不可行的位移已剔除）。设计、决断和缩减见 `exp1/README.md`。\n")

# ---------------- 1. main ----------------
MAIN = [t for t in ["B0", "R", "A10"] if t in types_all]
W("## 1. 主比较：B0 / R / A10\n")
hdr = ["策略", "std", "un6", "nd6", "un6−std（同一策略，匹配）", "nd6−std（8 任务，匹配）"]
tb = []
for ty in MAIN:
    tb.append([ty] + [srs(sr_on(rows, ty, c, tasks=tasks_for(c))) for c in ["std", "un6", "nd6"]]
              + [pc(paired_cond(rows, ty, "un6", "std")), pc(paired_cond(rows, ty, "nd6", "std", tasks=ND_TASKS))])
W(md_table(hdr, tb))
W("\n策略之间的配对差值（同一条件、同一 (seed, task, init)）：\n")
tb = []
for a, b in [("R", "B0"), ("A10", "R"), ("A10", "B0")]:
    if a in MAIN and b in MAIN:
        tb.append([f"{a} − {b}"] + [pc(paired(rows, a, b, c, tasks=tasks_for(c))) for c in ["std", "un6", "nd6"]])
W(md_table(["比较", "std", "un6", "nd6"], tb))

# ---------------- 2. mechanism variants ----------------
VAR = [t for t in ["E1noise", "E2wrong", "E3app", "E3holdout", "E5ctrl", "E5rt"] if t in types_all]
W("\n## 2. 机制实验：E1 / E2 / E3 / E5\n")
W("每个变体与 R（同样的数据量、只重渲染）和 A10（主增强）做配对比较。nd6 对 E 系列只跑了 init 0–6（每格 ≤168 个 episode），所以 nd6 的配对只在这些 init 上。\n")
tb = []
for ty in VAR:
    row = [ty]
    for c in ["std", "un6", "nd6"]:
        row.append(srs(sr_on(rows, ty, c, tasks=tasks_for(c))))
    tb.append(row)
W(md_table(["策略", "std", "un6", "nd6"], tb))
W("\n相对 R 和 A10 的配对差值：\n")
tb = []
for ty in VAR:
    for ref in ["R", "A10"]:
        tb.append([f"{ty} − {ref}"] + [pc(paired(rows, ty, ref, c, tasks=tasks_for(c))) for c in ["std", "un6", "nd6"]])
if "E5rt" in types_all and "E5ctrl" in types_all:
    tb.append(["E5rt − E5ctrl"] + [pc(paired(rows, "E5rt", "E5ctrl", c, tasks=tasks_for(c))) for c in ["std", "un6", "nd6"]])
W(md_table(["比较", "std", "un6", "nd6"], tb))
W("\n同一策略内部的条件差（匹配子集）：\n")
tb = [[ty, pc(paired_cond(rows, ty, "un6", "std")), pc(paired_cond(rows, ty, "nd6", "std", tasks=ND_TASKS))] for ty in VAR]
W(md_table(["策略", "un6 − std", "nd6 − std（8 任务）"], tb))

# figure 1: matched SR per type x cond
FT = [t for t in MAIN + VAR]
conds = ["std", "un6", "nd6"]
fig, ax = plt.subplots(figsize=(10, 3.8))
w = 0.26
for ci, c in enumerate(conds):
    K = keyset(rows, FT, [c], tasks=tasks_for(c))
    vals = [sr_on(rows, t, c, keys=K, tasks=tasks_for(c)) for t in FT]
    xs = np.arange(len(FT)) + (ci - 1) * (w + 0.02)
    srv = [v["sr"] if v else np.nan for v in vals]
    err = np.array([[v["sr"] - v["lo"], v["hi"] - v["sr"]] if v else [0, 0] for v in vals]).T
    ax.bar(xs, srv, w, color=PAL[ci], label=f"{c} (n={len(K)}/policy)" if K else c, zorder=2)
    ax.errorbar(xs, srv, yerr=err, fmt="none", ecolor=INK, elinewidth=1, capsize=0, zorder=3)
ax.set_xticks(np.arange(len(FT))); ax.set_xticklabels(FT)
ax.set_ylabel("Success rate (%)"); ax.set_ylim(0, 100); ax.grid(axis="y", color=GRID, zorder=0)
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig1_sr.png"), dpi=150); plt.close()
W("\n![各策略在 std/un6/nd6 下的成功率（每个条件在所有策略共有的 (seed,task,init) 上计算）](fig/fig1_sr.png)\n")

# ---------------- 3. held-out objects ----------------
HC = ["un6@bowl+plate", "un6@cheese+bottle"]
HT = [t for t in ["R", "A10", "E3holdout", "E3app"] if any(has(t, c) for c in HC)]
if HT:
    W("\n## 3. 留出物体（E3b）与外观（E3a）\n")
    W("`un6@bowl+plate`：只移动碗或盘子（E3holdout 训练时从没移动过它们）；`un6@cheese+bottle`：只移动奶酪或酒瓶（E3holdout 训练时移动过）。只取该物体在该任务里是无关物体的情况。init 0–9。\n")
    tb = []
    for ty in HT:
        tb.append([ty] + [srs(sr_on(rows, ty, c)) for c in HC] + [pc(paired(rows, ty, "R", c)) if ty != "R" else "-" for c in HC])
    W(md_table(["策略"] + HC + [f"{c} 相对 R" for c in HC], tb))

# ---------------- 4. dose ----------------
DT = [t for t in ["B0", "R", "A2", "A6", "A10"] if t in types_all]
W("\n## 4. 剂量与外推（E4）\n")
tb = []
for ty in ["A2", "A6"]:
    if ty in types_all:
        tb.append([ty] + [srs(sr_on(rows, ty, c, tasks=tasks_for(c))) for c in ["std", "un6", "nd6"]]
                  + [pc(paired(rows, ty, "R", c, tasks=tasks_for(c))) for c in ["std", "un6", "nd6"]])
if tb:
    W(md_table(["策略", "std", "un6", "nd6", "std 相对 R", "un6 相对 R", "nd6 相对 R"], tb))
DC = ["std", "un3", "un6", "un10", "un15"]
DX = [0, 3, 6, 10, 15]
avail = [c for c in DC if all(has(t, c) for t in DT)]
if len(avail) >= 3:
    K = keyset(rows, DT, avail)
    W(f"\n无关物体位移剂量曲线（所有策略、所有位移在同一组 (seed,task,init) 上，n={len(K)}/点；训练时 A2/A6/A10 的位移上限分别是 2/6/10 cm，15 cm 是外推）：\n")
    tb = []
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for i, ty in enumerate(DT):
        v = [sr_on(rows, ty, c, keys=K) for c in avail]
        xs = [DX[DC.index(c)] for c in avail]
        ax.plot(xs, [x["sr"] for x in v], color=PAL[i], lw=2, marker="o", ms=6, mec="white", mew=1.5, label=ty, zorder=3)
        ax.annotate(ty, (xs[-1], v[-1]["sr"]), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
        tb.append([ty] + [f"{x['sr']:.1f}" for x in v])
    ax.set_xlabel("Unneeded-object displacement (cm); 0 = std"); ax.set_ylabel("Success rate (%)"); ax.set_xticks(DX)
    ax.grid(axis="y", color=GRID, zorder=0); ax.legend(frameon=False, fontsize=8, loc="lower left")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig2_dose.png"), dpi=150); plt.close()
    W(md_table(["策略"] + avail, tb))
    W("\n![剂量曲线](fig/fig2_dose.png)\n")

# ---------------- 5. erasure ----------------
r2 = {}
rp = os.path.join(OUTD, "erasers", "dinov2", "report.json")
if os.path.exists(rp):
    rep = json.load(open(rp))
    r2 = {a: rep[a][a]["r2_before"] for a in ALL_OBJ + ["gripper"] if a in rep}
ET = [t for t in ["B0", "R", "A10", "E5rt"] if any(r["type"] == t and r["erase"] != "none" for r in rows)]
if ET:
    W("\n## 5. LEACE 擦除诊断\n")
    if os.path.exists(rp):
        tb = [[a, f"{rep[a][a]['r2_before']:.2f}", f"{rep[a][a]['r2_after']:.2f}",
               f"{np.mean([rep[a][b]['r2_before'] - rep[a][b]['r2_after'] for b in ALL_OBJ + ['gripper'] if b != a]):+.3f}",
               f"{rep[a]['rel_change_norm']:.3f}"] for a in ALL_OBJ + ["gripper", "rand1", "rand2"] if a in rep and a in rep[a]]
        W("擦除器检验（probe10 的 demo 45–49 上的 ridge 探针）：\n")
        W(md_table(["属性", "R² 擦除前", "R² 擦除后", "其他属性 R² 平均下降", "‖Δz‖/‖z−μ‖"], tb))
    er = erasure_analysis(rows, ET)
    W("\nU = SR(随机擦除) − SR(擦除该物体位置)，正值表示策略用到了这个信息。按“需要该物体的任务”和“不需要的任务”分组：\n")
    tb = []
    for ty in ET:
        g = er[ty]["groups"]
        f = lambda k: f"{g[k]['U']:+.1f} (n={g[k]['n']})" if k in g else "-"
        tb.append([ty, f"{er[ty]['sr_random']:.1f}", f(("ALL", "needed")), f(("ALL", "unneeded"))]
                  + [f((a, "needed")) + " / " + f((a, "unneeded")) for a in ALL_OBJ])
    W(md_table(["策略", "SR(随机擦除)", "U 需要的（合并）", "U 不需要的（合并）"] + [f"{a} 需要/不需要" for a in ALL_OBJ], tb))
    W("\n诊断格子（Holm 校正后 p<0.05 且 U>0 记为“被使用”；in_z = 探针 R² ≥ 0.5，四个物体都满足）：\n")
    tb = []
    for ty in ET:
        lab = diagnosis(er[ty], r2)
        cnt = {k: sum(v == k for v in lab.values()) for k in ["working", "form1", "form2", "wrongly_used", "ignored_ok"]}
        tb.append([ty] + [cnt[k] for k in cnt] + [", ".join(f"t{t}:{a}" for (t, a), v in sorted(lab.items()) if v == "wrongly_used") or "-"])
    W(md_table(["策略", "working", "Form 1", "Form 2", "Wrongly used", "ignored ok", "Wrongly used 的格子"], tb))
    # heatmap
    cmap = LinearSegmentedColormap.from_list("div", ["#f47230", "#e6e8eb", "#257de0"])
    fig, axs = plt.subplots(1, len(ET), figsize=(3.2 * len(ET), 3.6), squeeze=False)
    for k, ty in enumerate(ET):
        M = np.full((10, 4), np.nan)
        for (t, a), c in er[ty]["cells"].items():
            if a in ALL_OBJ:
                M[t, ALL_OBJ.index(a)] = c["U"]
        ax = axs[0, k]
        im = ax.imshow(M, cmap=cmap, vmin=-60, vmax=60, aspect="auto")
        for t in range(10):
            for j, a in enumerate(ALL_OBJ):
                if np.isnan(M[t, j]):
                    continue
                c = er[ty]["cells"][(t, a)]
                txt = f"{M[t, j]:+.0f}" + ("*" if c.get("used") else "")
                ax.text(j, t, txt, ha="center", va="center", fontsize=7, color=INK,
                        fontweight="bold" if a in NEEDED[t] else "normal")
        ax.set_xticks(range(4)); ax.set_xticklabels(ALL_OBJ, fontsize=8); ax.set_yticks(range(10))
        ax.set_yticklabels([f"t{t}" for t in range(10)], fontsize=8); ax.set_title(ty, fontsize=10, color=INK)
    fig.colorbar(im, ax=axs[0, :].tolist(), shrink=0.8, label="U (pp)")
    plt.savefig(os.path.join(FIG, "fig3_erase.png"), dpi=150, bbox_inches="tight"); plt.close()
    W("\n![擦除效应 U（粗体 = 该任务需要的物体，* = Holm 校正后显著且 U>0）](fig/fig3_erase.png)\n")

json.dump({"n": len(rows)}, open(os.path.join(REP, "results.json"), "w"))
open(os.path.join(REP, "results_tables.md"), "w").write("\n".join(out))
print("\n".join(out))
