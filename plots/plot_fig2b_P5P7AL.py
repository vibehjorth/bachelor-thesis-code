"""
plot_fig2b_P5P7AL.py
Samme som fig2b-plottet i build_fig2b_data_and_plot.py, men kun P5/P7/AL.
Laeser eksisterende results/fig2b_data.csv -- genberegner intet.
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
with open("results/fig2b_data.csv", newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row["family"] not in KEEP:
            continue
        rows.append((row["family"], float(row["beta"]), float(row["log_beta"]),
                      float(row["two_Tr_over_Tt"])))

colors = {"P5": "#1b6ba0", "P7": "#2a9d6f", "AL": "#d97a2b"}
markers = {"P5": "o", "P7": "s", "AL": "^"}

fig, ax = plt.subplots(figsize=(7, 5.5), constrained_layout=True)
for family in colors:
    sub = [r for r in rows if r[0] == family]
    if not sub:
        continue
    sub.sort(key=lambda r: r[2])
    xs = [r[2] for r in sub]
    ys = [r[3] for r in sub]
    ax.scatter(xs, ys, marker=markers[family], color=colors[family],
               s=60, label=family, edgecolor="white", linewidths=0.5, zorder=3)

ax.axhline(1.8, color="gray", linewidth=0.8, linestyle="--")

ax.set_xlabel(r"$\log\ \beta$")
ax.set_ylabel(r"$2T_r/T_t$")
ax.set_xlim(-4, 0)
ax.set_ylim(0.95, 2.65)
ax.grid(alpha=0.2)
ax.set_title("Reproduction", fontsize=20, fontweight="bold")
fig.savefig("results/fig2b_reproduction_P5P7AL.png", dpi=200)
print("Gemt: results/fig2b_reproduction_P5P7AL.png")
