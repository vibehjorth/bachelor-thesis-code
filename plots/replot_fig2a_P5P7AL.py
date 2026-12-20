"""
replot_fig2a_P5P7AL.py
Re-plots the P5/P7/AL fig2a figure from the already-computed
results/fig2a_data.csv, with axis limits matching the Londrillo
reference plot. Does NOT rerun the snapshot-reading computation
in build_fig2a_data_and_plot.py -- just re-draws from the CSV.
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
colors = {"P5": "#1b6ba0", "P7": "#2a9d6f", "AL": "#d97a2b"}
markers = {"P5": "o", "P7": "s", "AL": "^"}

rows = []
with open("results/fig2a_data.csv", newline="") as f:
    for row in csv.DictReader(f):
        if row["family"] not in KEEP:
            continue
        rows.append((row["family"], float(row["log_beta"]), float(row["r_a_over_r_half"])))

fig, ax = plt.subplots(figsize=(7, 5.5), constrained_layout=True)
for family in colors:
    sub = sorted([r for r in rows if r[0] == family], key=lambda r: r[1])
    if not sub:
        continue
    ax.scatter([r[1] for r in sub], [r[2] for r in sub],
               marker=markers[family], color=colors[family], s=60,
               label=family, edgecolor="white", linewidths=0.5, zorder=3)

ax.set_xlabel(r"$\log\ \beta$")
ax.set_ylabel(r"$r_a/r_{0.5}$")
ax.set_xlim(-4, 0)
ax.set_ylim(0.1, 1.5)
ax.grid(alpha=0.2)
ax.set_title("Reproduction", fontsize=20, fontweight="bold")
fig.savefig("results/fig2a_reproduction_P5P7AL.png", dpi=200)
print("Gemt: results/fig2a_reproduction_P5P7AL.png")
