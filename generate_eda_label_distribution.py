import matplotlib.pyplot as plt
import pandas as pd

# =========================
# Data
# =========================
classes = [
    "Agriculture & Fisheries",
    "Banking & Finance",
    "Consumer, Retail & F&B",
    "Energy & Mining",
    "Healthcare & Pharma",
    "Property & Construction",
    "Technology & Telecom",
    "Transport & Automotive"
]

balanced_df = pd.DataFrame({
    "Industry Class": classes,
    "Final Samples": [1500] * 8
})

balanced_df = balanced_df.sort_values("Final Samples", ascending=True)

# =========================
# Canvas setup
# 832 x 1400 px
# =========================
dpi = 160
fig_width = 832 / dpi
fig_height = 1400 / dpi

fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=dpi)

# =========================
# Plot
# =========================
bars = ax.barh(
    balanced_df["Industry Class"],
    balanced_df["Final Samples"],
    height=0.62
)

# =========================
# Styling
# =========================
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)
ax.spines["bottom"].set_linewidth(0.8)

ax.xaxis.grid(True, linestyle="--", linewidth=0.7, alpha=0.35)
ax.yaxis.grid(False)

ax.tick_params(axis="x", labelsize=9)
ax.tick_params(axis="y", labelsize=9, length=0)

ax.set_xlabel("Number of Articles", fontsize=10, labelpad=10)
ax.set_ylabel("")

# =========================
# Title and subtitle
# =========================
fig.text(
    0.08, 0.965,
    "Final Balanced Dataset",
    fontsize=18,
    fontweight="bold",
    ha="left",
    va="top"
)

fig.text(
    0.08, 0.935,
    "Balanced class distribution used for final model training",
    fontsize=10.5,
    ha="left",
    va="top"
)

# =========================
# Value labels
# =========================
x_max = balanced_df["Final Samples"].max()
ax.set_xlim(0, x_max * 1.22)

for bar in bars:
    width = bar.get_width()
    y = bar.get_y() + bar.get_height() / 2
    ax.text(
        width + (x_max * 0.02),
        y,
        f"{int(width):,}",
        va="center",
        ha="left",
        fontsize=9,
        fontweight="semibold"
    )

# =========================
# Insight box
# =========================
insight_text = (
    "Key Insight\n"
    "• Each industry class contains 1,500 samples\n"
    "• Total final modeling dataset: 12,000 rows\n"
    "• Balancing reduces class dominance during training"
)

fig.text(
    0.08, 0.08,
    insight_text,
    fontsize=9.5,
    ha="left",
    va="bottom",
    bbox=dict(boxstyle="round,pad=0.55", facecolor="white", edgecolor="black", linewidth=0.8)
)

# =========================
# Footer
# =========================
fig.text(
    0.08, 0.03,
    "Applied NLP Project — Final Balanced Dataset",
    fontsize=8.5,
    ha="left",
    va="bottom"
)

# =========================
# Layout and save
# =========================
plt.tight_layout(rect=[0.06, 0.14, 0.96, 0.9])
plt.savefig("final_balanced_distribution_832x1400.png", dpi=dpi, bbox_inches="tight", facecolor="white")
plt.show()