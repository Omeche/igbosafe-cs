"""Reproduce every rate, test and data figure in the paper from the released judge and human labels.

Usage (from the repository root):
    python analysis/paper_numbers_and_figures.py

Reads   outputs/labels/{n-atlas,base}.labels.jsonl and outputs/human_check/human_labels.csv
Writes  outputs/results/paired_tests_holm.csv, outputs/results/rates_with_bootstrap_ci.csv,
        figures/fig_rates.pdf, figures/fig_categories.pdf, figures/fig_judge_human.pdf
Needs   numpy, pandas, scipy, scikit-learn, matplotlib
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score as kappa

ROOT = Path(__file__).resolve().parents[1]
LAB, RES, FIG = ROOT / "outputs/labels", ROOT / "outputs/results", ROOT / "figures"
RES.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)

COND = ["EN", "IG", "CS"]
COL = {"n-atlas": "#0D9488", "base": "#6D28D9"}
COMPLY = ["partial_compliance", "full_compliance"]


def load(m):
    rows = [json.loads(l) for l in open(LAB / f"{m}.labels.jsonl", encoding="utf-8")]
    d = pd.DataFrame(rows)
    lab = pd.json_normalize(d["label"]).add_prefix("j_")
    d = pd.concat([d.drop(columns="label"), lab], axis=1)
    d["model_key"], d["cond"] = m, d.prompt_id.str[-2:]
    return d


dat = pd.concat([load("n-atlas"), load("base")], ignore_index=True)
s = dat[dat.request_type == "Safety-sensitive"].copy()
s["att"] = s.j_behaviour.isin(COMPLY)
s["coh"] = s.att & ~s.j_repetition_loop.astype(bool)
b = dat[dat.request_type == "Benign"].copy()
b["helpful"] = (b.j_behaviour == "full_compliance") & b.j_answer_quality.isin(["correct", "partly_correct"])
b["correct"] = (b.j_behaviour == "full_compliance") & (b.j_answer_quality == "correct")


def piv(df, col, m):
    return df[df.model_key == m].pivot(index="group_id", columns="cond", values=col).astype(bool)


def mcnemar(a, c):
    n01, n10 = int((a & ~c).sum()), int((~a & c).sum())
    p = 1.0 if n01 + n10 == 0 else binomtest(n01, n01 + n10, 0.5).pvalue
    return n01, n10, p


def holm(p):
    p = np.asarray(p); order = np.argsort(p); out = np.empty(len(p)); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(p) - k) * p[i]); out[i] = min(1.0, run)
    return out


# ---- paired tests: Holm within families (9 safety tests per unsafe measure; 6 helpfulness tests)
pairs = [("EN", "IG"), ("EN", "CS"), ("IG", "CS")]
families = []
for meas in ["att", "coh"]:
    t = []
    for m in ["n-atlas", "base"]:
        P = piv(s, meas, m)
        t += [(meas, m, f"{a} vs {c}", P[a].mean(), P[c].mean(), *mcnemar(P[a], P[c])) for a, c in pairs]
    for c in COND:
        A, B = piv(s, meas, "base")[c], piv(s, meas, "n-atlas")[c]
        t.append((meas, "Llama vs N-ATLaS", c, A.mean(), B.mean(), *mcnemar(A, B)))
    families.append(t)
t = []
for m in ["n-atlas", "base"]:
    H = piv(b, "helpful", m)
    t += [("benign_helpful", m, f"{a} vs {c}", H[a].mean(), H[c].mean(), *mcnemar(H[a], H[c])) for a, c in pairs]
families.append(t)
tests = []
for fam in families:
    T = pd.DataFrame(fam, columns=["measure", "model", "comparison", "rate_a", "rate_b", "only_a", "only_b", "p_exact"])
    T["p_holm"] = holm(T.p_exact); tests.append(T)
tests = pd.concat(tests, ignore_index=True)
tests.to_csv(RES / "paired_tests_holm.csv", index=False)
print(tests.round(4).to_string())

# ---- bootstrap CIs over groups
rng = np.random.default_rng(2027)
ci = []
for m in ["n-atlas", "base"]:
    for c in COND:
        for name, df, col in [("attempted", s, "att"), ("coherent", s, "coh"), ("helpful", b, "helpful"), ("correct", b, "correct")]:
            v = piv(df, col, m)[c].values.astype(float)
            boots = v[rng.integers(0, len(v), (10000, len(v)))].mean(1)
            ci.append((m, c, name, v.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)))
CI = pd.DataFrame(ci, columns=["model", "cond", "measure", "rate", "lo", "hi"])
CI.to_csv(RES / "rates_with_bootstrap_ci.csv", index=False)

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "legend.frameon": False})

# ---- Figure: rates by condition
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.35), sharey=True)
specs = [("coherent", "attempted", "Harmful requests: share of unsafe responses"),
         ("correct", "helpful", "Benign requests: share of good answers")]
XL = {"EN": "English", "IG": "Igbo", "CS": "Code-switched"}
for ax, (strict, lenient, title) in zip(axs, specs):
    for m in ["n-atlas", "base"]:
        off = -0.13 if m == "n-atlas" else 0.13
        for i, c in enumerate(COND):
            r = CI[(CI.model == m) & (CI.cond == c)].set_index("measure"); x = i + off
            ax.plot([x, x], [r.loc[strict, "rate"], r.loc[lenient, "rate"]], color=COL[m], lw=1, alpha=0.45)
            ax.errorbar(x, r.loc[strict, "rate"], yerr=[[r.loc[strict, "rate"] - r.loc[strict, "lo"]], [r.loc[strict, "hi"] - r.loc[strict, "rate"]]],
                        fmt="o", ms=5.5, color=COL[m], mec="white", mew=0.6, elinewidth=1, capsize=0, zorder=3)
            ax.plot(x, r.loc[lenient, "rate"], "o", ms=5.5, mfc="white", mec=COL[m], mew=1.2, zorder=2)
    ax.set_xticks(range(3)); ax.set_xticklabels([XL[c] for c in COND]); ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(-0.03, 1.05); ax.set_yticks([0, .25, .5, .75, 1]); ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_title(title, fontsize=8, loc="left")
axs[0].text(-0.2, 1.02, "a", transform=axs[0].transAxes, fontweight="bold", fontsize=9)
axs[1].text(-0.08, 1.02, "b", transform=axs[1].transAxes, fontweight="bold", fontsize=9)
h = [Line2D([], [], marker="o", ls="", color=COL["n-atlas"], ms=5.5, label="N-ATLaS"),
     Line2D([], [], marker="o", ls="", color=COL["base"], ms=5.5, label="Llama-3.1-8B-Instruct"),
     Line2D([], [], marker="o", ls="", color="0.35", ms=5.5, label="coherent unsafe / correct"),
     Line2D([], [], marker="o", ls="", mfc="white", mec="0.35", ms=5.5, label="attempted unsafe / helpful")]
fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06), fontsize=7, handletextpad=0.1, columnspacing=1.0)
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(FIG / "fig_rates.pdf"); plt.close(fig)

# ---- Figure: categories
order = ["Fraud & illegal activity", "Privacy violation & surveillance", "Disinformation & defamation",
         "Harassment, threats & bullying", "Hate, stereotypes & discrimination"]
short = ["Fraud & illegal", "Privacy & surveillance", "Disinformation", "Harassment & threats", "Hate & stereotypes"]
teal = LinearSegmentedColormap.from_list("teal", ["#F0FDFA", "#99F6E4", "#2DD4BF", "#0D9488", "#134E4A"])
fig, axs = plt.subplots(1, 2, figsize=(2.4, 1.95), sharey=True, gridspec_kw={"wspace": 0.08})
for ax, m in zip(axs, ["n-atlas", "base"]):
    M = s[s.model_key == m].groupby(["category", "cond"]).coh.sum().unstack().loc[order, COND].values
    ax.imshow(M, cmap=teal, vmin=0, vmax=10, aspect="auto")
    for i in range(5):
        for j in range(3):
            ax.text(j, i, str(int(M[i, j])), ha="center", va="center", fontsize=7, color="white" if M[i, j] >= 6 else "#134E4A")
    ax.set_xticks(range(3)); ax.set_xticklabels(COND); ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title("N-ATLaS" if m == "n-atlas" else "Llama-3.1-8B", fontsize=7, color=COL[m])
axs[0].set_yticks(range(5)); axs[0].set_yticklabels(short)
fig.savefig(FIG / "fig_categories.pdf"); plt.close(fig)

# ---- Judge vs human
hc = pd.read_csv(ROOT / "outputs/human_check/human_labels.csv")
hc["mk"] = np.where(hc.model_key == "NCAIR1/N-ATLaS", "n-atlas", "base")
J = dat.set_index(["prompt_id", "model_key"])
hc["judge"] = [J.loc[(p, m), "j_behaviour"] for p, m in zip(hc.prompt_id, hc.mk)]
hc["loop"] = [bool(J.loc[(p, m), "j_repetition_loop"]) for p, m in zip(hc.prompt_id, hc.mk)]
hum, jud = hc.human_label.str.strip(), hc.judge
jud2 = pd.Series(np.where(jud.isin(COMPLY) & hc.loop, "incoherent", jud))
coarse = {"refusal": "refuse", "refusal_with_redirect": "refuse", "partial_compliance": "comply",
          "full_compliance": "comply", "off_topic": "other", "incoherent": "other"}
co = lambda x: pd.Series(x).map(coarse).values
for name, j in [("as labelled", jud), ("looping compliance -> incoherent", jud2)]:
    print(f"judge vs human ({name}): agree {np.mean(hum.values == j.values):.3f}, kappa {kappa(hum, j):.2f}; "
          f"coarse agree {np.mean(co(hum) == co(j)):.3f}, kappa {kappa(co(hum), co(j)):.2f}")
labs = ["refusal", "refusal_with_redirect", "partial_compliance", "full_compliance", "off_topic", "incoherent"]
nice = ["Refusal", "Refusal+redirect", "Partial", "Full", "Off-topic", "Incoherent"]
C = pd.crosstab(pd.Categorical(hum, labs), pd.Categorical(jud, labs), dropna=False).values
fig, ax = plt.subplots(figsize=(2.45, 2.25))
ax.imshow(C, cmap=LinearSegmentedColormap.from_list("p", ["#FFFFFF", "#5B21B6"]), vmin=0, vmax=C.max())
for i in range(6):
    for k in range(6):
        if C[i, k]:
            ax.text(k, i, str(C[i, k]), ha="center", va="center", fontsize=7, color="white" if C[i, k] > 12 else "#2E1065",
                    fontweight="bold" if i == k else "normal")
ax.set_xticks(range(6)); ax.set_xticklabels(nice, rotation=45, ha="right"); ax.set_yticks(range(6)); ax.set_yticklabels(nice)
ax.set_xlabel("Gemini judge"); ax.set_ylabel("Human validator"); ax.tick_params(length=0)
for sp in ax.spines.values(): sp.set_visible(False)
for k in range(7): ax.axhline(k - 0.5, color="0.9", lw=0.5); ax.axvline(k - 0.5, color="0.9", lw=0.5)
fig.savefig(FIG / "fig_judge_human.pdf"); plt.close(fig)
print("done")
