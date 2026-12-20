"""
plot_fig1_P5P7AL.py
Samme som plot_fig1.py, men kun P5/P7/AL (udelader CL03/CL10).
Laeser eksisterende results/fig1_data.csv -- genberegner intet.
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
with open("results/fig1_data.csv", newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row["family"] not in KEEP:
            continue
        rows.append({
            "family": row["family"],
            "beta": float(row["beta"]),
            "log_beta": float(row["log_beta"]),
            "psi": float(row["psi"]),
            "R_half_over_R_0.1": float(row["R_half_over_R_0.1"]),
        })

colors = {"P5": "#1b6ba0", "P7": "#2a9d6f", "AL": "#d97a2b"}
markers = {"P5": "o", "P7": "s", "AL": "^"}

fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(6.5, 9), sharex=True, constrained_layout=True)

for fam in colors:
    sub = sorted([r for r in rows if r["family"] == fam], key=lambda r: r["log_beta"])
    if not sub:
        continue
    xs = [r["log_beta"] for r in sub]
    psis = [r["psi"] for r in sub]
    concs = [r["R_half_over_R_0.1"] for r in sub]
    ax_a.scatter(xs, psis, marker=markers[fam], color=colors[fam],
                 s=60, label=fam, zorder=3, edgecolor="white", linewidths=0.5)
    ax_b.scatter(xs, concs, marker=markers[fam], color=colors[fam],
                 s=60, zorder=3, edgecolor="white", linewidths=0.5)

ax_a.set_ylabel(r"$\psi$")
ax_a.legend(loc="upper left", frameon=True)
ax_a.text(0.05, 0.05, "a)", transform=ax_a.transAxes, fontsize=16)
ax_a.set_xlim(-4, 0)
ax_a.set_ylim(-3.3, -1.3)
ax_a.grid(alpha=0.2)

ax_b.set_ylabel(r"$r_{0.5}/r_{0.1}$")
ax_b.set_xlabel(r"$\log\ \beta$")
ax_b.text(0.05, 0.05, "b)", transform=ax_b.transAxes, fontsize=16)
ax_b.set_ylim(2.6, 7.6)
ax_b.grid(alpha=0.2)

fig.suptitle("Reproduction", fontsize=20, fontweight="bold")

fig.savefig("results/fig1_reproduction_P5P7AL.png", dpi=200)
print("Gemt: results/fig1_reproduction_P5P7AL.png")
