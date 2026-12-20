"""
plot_fig5_P5P7AL.py
Samme som plot_fig5_v2.py, men kun P5/P7/AL.
Laeser eksisterende results/axis_ratios_v2.csv -- genberegner intet.
"""
import csv
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 14,
    "axes.labelsize": 18,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 13,
})

KEEP = ("P5", "P7", "AL")

rows = []
with open("results/axis_ratios_v2.csv", newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row["family"] not in KEEP:
            continue
        rows.append({
            "family": row["family"],
            "beta": float(row["beta"]),
            "b_over_a": float(row["b_over_a"]),
            "c_over_a": float(row["c_over_a"]),
        })

fam_colors = {"P5": "#1b6ba0", "P7": "#2a9d6f", "AL": "#d97a2b"}
fam_markers = {"P5": "o", "P7": "s", "AL": "^"}

def beta_bin(b):
    if b < 0.05:
        return "beta < 0.05"
    elif b < 0.13:
        return "0.05 <= beta < 0.13"
    else:
        return "beta >= 0.13"

bin_colors = {
    "beta < 0.05": "#f2c14e",
    "0.05 <= beta < 0.13": "#e8702a",
    "beta >= 0.13": "#8c1c13",
}
bin_order = ["beta < 0.05", "0.05 <= beta < 0.13", "beta >= 0.13"]

fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12, 5.5), constrained_layout=True)

for fam in fam_colors:
    sub = [r for r in rows if r["family"] == fam]
    if not sub:
        continue
    ax_a.scatter([r["b_over_a"] for r in sub], [r["c_over_a"] for r in sub],
                 marker=fam_markers[fam], color=fam_colors[fam], s=60,
                 label=fam, edgecolor="white", linewidths=0.5, zorder=3)

for b in bin_order:
    sub = [r for r in rows if beta_bin(r["beta"]) == b]
    if not sub:
        continue
    ax_b.scatter([r["b_over_a"] for r in sub], [r["c_over_a"] for r in sub],
                 marker="o", color=bin_colors[b], s=60,
                 label=b, edgecolor="white", linewidths=0.5, zorder=3)

for ax, letter in [(ax_a, "a)"), (ax_b, "b)")]:
    ax.set_xlabel(r"$b/a$")
    ax.set_ylabel(r"$c/a$")
    ax.set_xlim(0.35, 1.05)
    ax.set_ylim(0.2, 1.05)
    ax.plot([0.2, 1.05], [0.2, 1.05], color="gray", linewidth=0.6, linestyle=":")
    ax.text(0.05, 0.92, letter, transform=ax.transAxes, fontsize=16)
    ax.grid(alpha=0.2)

ax_b.legend(loc="lower right", frameon=True)

fig.suptitle("Reproduction", fontsize=20, fontweight="bold")

fig.savefig("results/fig5_reproduction_v2_P5P7AL.png", dpi=200)
print("Gemt: results/fig5_reproduction_v2_P5P7AL.png")
