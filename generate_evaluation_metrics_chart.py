import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# =========================================================
# Canvas setup: exact 832 x 1400 px
# =========================================================

WIDTH_PX = 832
HEIGHT_PX = 1400
DPI = 160

FIG_W = WIDTH_PX / DPI
FIG_H = HEIGHT_PX / DPI

# =========================================================
# Data
# =========================================================

metrics = [
    {
        "label": "Validation Accuracy",
        "value": 96.75,
        "note": "Overall correct predictions on validation data"
    },
    {
        "label": "Validation Macro F1-score",
        "value": 96.74,
        "note": "Fair class-level performance on validation data"
    },
    {
        "label": "Test Accuracy",
        "value": 96.50,
        "note": "Overall correct predictions on unseen test data"
    },
    {
        "label": "Test Macro F1-score",
        "value": 96.50,
        "note": "Fair class-level performance on unseen test data"
    }
]

# =========================================================
# Colors
# =========================================================

NAVY = "#081A3D"
BLUE = "#2563EB"
CYAN = "#06B6D4"
DARK = "#1E293B"
GRAY = "#64748B"
LIGHT_GRAY = "#F8FAFC"
CARD_BORDER = "#D7DEE8"
BLUE_BG = "#EFF6FF"
CYAN_BG = "#ECFEFF"
WHITE = "#FFFFFF"

# =========================================================
# Figure setup
# =========================================================

fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI)
fig.patch.set_facecolor(WHITE)

ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

# =========================================================
# Header
# =========================================================

ax.text(
    0.075, 0.955,
    "Evaluation Metrics\n& Results",
    fontsize=26,
    fontweight="bold",
    color=NAVY,
    ha="left",
    va="top",
    linespacing=1.0
)

ax.text(
    0.075, 0.865,
    "Fine-tuned IndoBERT performance on validation and test sets",
    fontsize=11,
    color=GRAY,
    ha="left",
    va="top"
)

ax.plot(
    [0.075, 0.36],
    [0.842, 0.842],
    color=CYAN,
    linewidth=4,
    solid_capstyle="round"
)

# =========================================================
# Summary strip
# =========================================================

summary_x = 0.075
summary_y = 0.765
summary_w = 0.85
summary_h = 0.055

summary = FancyBboxPatch(
    (summary_x, summary_y),
    summary_w,
    summary_h,
    boxstyle="round,pad=0.012,rounding_size=0.018",
    linewidth=1,
    edgecolor=CARD_BORDER,
    facecolor=LIGHT_GRAY
)
ax.add_patch(summary)

ax.text(
    summary_x + 0.025,
    summary_y + summary_h / 2,
    "Model",
    fontsize=9.5,
    fontweight="bold",
    color=GRAY,
    ha="left",
    va="center"
)

ax.text(
    summary_x + 0.145,
    summary_y + summary_h / 2,
    "Fine-Tuned IndoBERT",
    fontsize=13,
    fontweight="bold",
    color=NAVY,
    ha="left",
    va="center"
)

ax.text(
    summary_x + summary_w - 0.025,
    summary_y + summary_h / 2,
    "8 Industry Classes",
    fontsize=11,
    fontweight="bold",
    color=BLUE,
    ha="right",
    va="center"
)

# =========================================================
# Metric cards
# =========================================================

card_x = 0.075
card_w = 0.85
card_h = 0.115
start_y = 0.610
gap = 0.035

for i, item in enumerate(metrics):
    y = start_y - i * (card_h + gap)

    is_validation = "Validation" in item["label"]
    bg = BLUE_BG if is_validation else CYAN_BG
    accent = BLUE if is_validation else CYAN

    card = FancyBboxPatch(
        (card_x, y),
        card_w,
        card_h,
        boxstyle="round,pad=0.016,rounding_size=0.022",
        linewidth=1.1,
        edgecolor=CARD_BORDER,
        facecolor=bg
    )
    ax.add_patch(card)

    # Left label
    ax.text(
        card_x + 0.035,
        y + card_h - 0.030,
        item["label"],
        fontsize=13,
        fontweight="bold",
        color=DARK,
        ha="left",
        va="top"
    )

    ax.text(
        card_x + 0.035,
        y + card_h - 0.060,
        item["note"],
        fontsize=8.5,
        color=GRAY,
        ha="left",
        va="top"
    )

    # Big value
    ax.text(
        card_x + card_w - 0.035,
        y + card_h - 0.030,
        f"{item['value']:.2f}%",
        fontsize=24,
        fontweight="bold",
        color=NAVY,
        ha="right",
        va="top"
    )

    # Progress bar
    bar_x = card_x + 0.035
    bar_y = y + 0.025
    bar_w = card_w - 0.070
    bar_h = 0.013

    bar_bg = FancyBboxPatch(
        (bar_x, bar_y),
        bar_w,
        bar_h,
        boxstyle="round,pad=0.001,rounding_size=0.007",
        linewidth=0,
        facecolor="#DCE6F2"
    )
    ax.add_patch(bar_bg)

    fill_w = bar_w * (item["value"] / 100)

    bar_fill = FancyBboxPatch(
        (bar_x, bar_y),
        fill_w,
        bar_h,
        boxstyle="round,pad=0.001,rounding_size=0.007",
        linewidth=0,
        facecolor=accent
    )
    ax.add_patch(bar_fill)

# =========================================================
# Mini comparison note
# =========================================================

note_x = 0.075
note_y = 0.105
note_w = 0.85
note_h = 0.145

note_box = FancyBboxPatch(
    (note_x, note_y),
    note_w,
    note_h,
    boxstyle="round,pad=0.018,rounding_size=0.022",
    linewidth=1.1,
    edgecolor=CARD_BORDER,
    facecolor=WHITE
)
ax.add_patch(note_box)

ax.text(
    note_x + 0.030,
    note_y + note_h - 0.032,
    "Key Interpretation",
    fontsize=15,
    fontweight="bold",
    color=NAVY,
    ha="left",
    va="top"
)

interpretation = (
    "Validation and test scores are very close, indicating stable model performance.\n"
    "Macro F1-score is included to evaluate all 8 industry classes more fairly.\n"
    "The result shows strong performance on the weak-labeled evaluation dataset."
)

ax.text(
    note_x + 0.030,
    note_y + note_h - 0.072,
    interpretation,
    fontsize=9.3,
    color=DARK,
    ha="left",
    va="top",
    linespacing=1.6
)

# =========================================================
# Footer
# =========================================================

ax.text(
    0.075,
    0.045,
    "Applied NLP Project — Industry Relevance Scoring System",
    fontsize=8.5,
    color=GRAY,
    ha="left",
    va="bottom"
)

ax.text(
    0.925,
    0.045,
    "Evaluation Evidence",
    fontsize=8.5,
    color=GRAY,
    ha="right",
    va="bottom"
)

# =========================================================
# Save
# Do not use bbox_inches='tight' because it changes image size
# =========================================================

plt.savefig(
    "evaluation_metrics_832x1400_clean.png",
    dpi=DPI,
    facecolor=WHITE
)

plt.show()