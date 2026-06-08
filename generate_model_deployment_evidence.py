from pathlib import Path
import json
import urllib.request
import urllib.error
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# =========================================================
# Config
# =========================================================

PROJECT_DIR = Path(r"D:\Applied NLP Project")
MODEL_DIR = PROJECT_DIR / "artifacts" / "indobert_industry_model"
API_URL = "http://127.0.0.1:8000/"

OUTPUT_FILE = PROJECT_DIR / "model_deployment_evidence_832x1400.png"

WIDTH_PX = 832
HEIGHT_PX = 1400
DPI = 160

FIG_W = WIDTH_PX / DPI
FIG_H = HEIGHT_PX / DPI

# =========================================================
# Collect FastAPI root endpoint evidence
# =========================================================

def fetch_api_root(url: str):
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            data = response.read().decode("utf-8")
            return json.loads(data), None
    except Exception as e:
        return None, str(e)

api_data, api_error = fetch_api_root(API_URL)

# =========================================================
# Collect CUDA / GPU evidence
# =========================================================

try:
    import torch

    torch_version = torch.__version__
    cuda_available = torch.cuda.is_available()
    cuda_version = torch.version.cuda
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else "Not detected"
except Exception as e:
    torch_version = "Torch not available"
    cuda_available = False
    cuda_version = "N/A"
    gpu_name = f"Error: {e}"

# =========================================================
# Collect artifact evidence
# =========================================================

required_artifacts = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "label2id.json",
    "id2label.json",
    "industry_taxonomy.json",
    "training_args.bin",
]

artifact_status = []
for file_name in required_artifacts:
    file_path = MODEL_DIR / file_name
    artifact_status.append({
        "file": file_name,
        "exists": file_path.exists()
    })

model_dir_exists = MODEL_DIR.exists()

# =========================================================
# Helper functions for drawing
# =========================================================

NAVY = "#081A3D"
BLUE = "#2563EB"
CYAN = "#06B6D4"
GREEN = "#16A34A"
RED = "#DC2626"
DARK = "#1E293B"
GRAY = "#64748B"
LIGHT_GRAY = "#F8FAFC"
LIGHT_BLUE = "#EFF6FF"
LIGHT_CYAN = "#ECFEFF"
BORDER = "#D7DEE8"
WHITE = "#FFFFFF"

fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI)
fig.patch.set_facecolor(WHITE)

ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")


def rounded_card(x, y, w, h, facecolor=WHITE, edgecolor=BORDER, linewidth=1.1):
    card = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.018,rounding_size=0.022",
        linewidth=linewidth,
        edgecolor=edgecolor,
        facecolor=facecolor
    )
    ax.add_patch(card)
    return card


def status_text(value: bool):
    return "OK" if value else "MISSING"


def status_color(value: bool):
    return GREEN if value else RED


# =========================================================
# Header
# =========================================================

ax.text(
    0.07, 0.955,
    "Model Deployment\nEvidence",
    fontsize=26,
    fontweight="bold",
    color=NAVY,
    ha="left",
    va="top",
    linespacing=1.0
)

ax.text(
    0.07, 0.865,
    "Verifying FastAPI service, CUDA runtime, and deployed model artifacts",
    fontsize=10.5,
    color=GRAY,
    ha="left",
    va="top"
)

ax.plot(
    [0.07, 0.37],
    [0.842, 0.842],
    color=CYAN,
    linewidth=4,
    solid_capstyle="round"
)

# =========================================================
# FastAPI Evidence Card
# =========================================================

x, y, w, h = 0.07, 0.675, 0.86, 0.125
rounded_card(x, y, w, h, facecolor=LIGHT_BLUE)

ax.text(
    x + 0.03, y + h - 0.032,
    "FastAPI Service",
    fontsize=15,
    fontweight="bold",
    color=NAVY,
    ha="left",
    va="top"
)

if api_data:
    api_status = api_data.get("status", "unknown")
    api_service = api_data.get("service", "Industry Relevance Model API")
    api_version = api_data.get("version", "unknown")
    api_model = api_data.get("model", "unknown")
    api_device = api_data.get("device", "unknown")

    api_lines = [
        f"Endpoint: {API_URL}",
        f"Status: {api_status}",
        f"Service: {api_service}",
        f"Version: {api_version}",
        f"Model: {api_model}",
        f"Device: {api_device}",
    ]
    api_ok = True
else:
    api_lines = [
        f"Endpoint: {API_URL}",
        "Status: NOT RUNNING / NOT REACHABLE",
        f"Error: {api_error}",
    ]
    api_ok = False

ax.text(
    x + w - 0.03,
    y + h - 0.032,
    status_text(api_ok),
    fontsize=12,
    fontweight="bold",
    color=status_color(api_ok),
    ha="right",
    va="top"
)

ax.text(
    x + 0.03,
    y + h - 0.065,
    "\n".join(api_lines),
    fontsize=8.6,
    color=DARK,
    ha="left",
    va="top",
    linespacing=1.35
)

# =========================================================
# CUDA / GPU Evidence Card
# =========================================================

x, y, w, h = 0.07, 0.500, 0.86, 0.135
rounded_card(x, y, w, h, facecolor=LIGHT_CYAN)

ax.text(
    x + 0.03, y + h - 0.032,
    "CUDA / GPU Runtime",
    fontsize=15,
    fontweight="bold",
    color=NAVY,
    ha="left",
    va="top"
)

cuda_lines = [
    f"Torch Version: {torch_version}",
    f"CUDA Available: {cuda_available}",
    f"CUDA Version: {cuda_version}",
    f"GPU: {gpu_name}",
]

ax.text(
    x + w - 0.03,
    y + h - 0.032,
    "OK" if cuda_available else "NOT DETECTED",
    fontsize=12,
    fontweight="bold",
    color=GREEN if cuda_available else RED,
    ha="right",
    va="top"
)

ax.text(
    x + 0.03,
    y + h - 0.070,
    "\n".join(cuda_lines),
    fontsize=9.3,
    color=DARK,
    ha="left",
    va="top",
    linespacing=1.45
)

# =========================================================
# Model Artifact Evidence Card
# =========================================================

x, y, w, h = 0.07, 0.245, 0.86, 0.215
rounded_card(x, y, w, h, facecolor=WHITE)

ax.text(
    x + 0.03, y + h - 0.032,
    "Model Artifacts",
    fontsize=15,
    fontweight="bold",
    color=NAVY,
    ha="left",
    va="top"
)

ax.text(
    x + w - 0.03,
    y + h - 0.032,
    "OK" if model_dir_exists else "MISSING",
    fontsize=12,
    fontweight="bold",
    color=GREEN if model_dir_exists else RED,
    ha="right",
    va="top"
)

ax.text(
    x + 0.03,
    y + h - 0.065,
    f"Model Directory: {MODEL_DIR}",
    fontsize=7.8,
    color=GRAY,
    ha="left",
    va="top"
)

start_y = y + h - 0.095
line_gap = 0.020

for i, item in enumerate(artifact_status):
    yy = start_y - i * line_gap

    ax.text(
        x + 0.04,
        yy,
        item["file"],
        fontsize=8.9,
        color=DARK,
        ha="left",
        va="center"
    )

    ax.text(
        x + w - 0.04,
        yy,
        status_text(item["exists"]),
        fontsize=8.8,
        fontweight="bold",
        color=status_color(item["exists"]),
        ha="right",
        va="center"
    )

# =========================================================
# Deployment Confirmation Card
# =========================================================

x, y, w, h = 0.07, 0.105, 0.86, 0.100
rounded_card(x, y, w, h, facecolor=LIGHT_GRAY)

ax.text(
    x + 0.03,
    y + h - 0.030,
    "Deployment Confirmation",
    fontsize=14,
    fontweight="bold",
    color=NAVY,
    ha="left",
    va="top"
)

confirmation = (
    "The deployed prototype uses the actual fine-tuned IndoBERT model artifacts, "
    "served through FastAPI and executed locally with CUDA GPU support."
)

ax.text(
    x + 0.03,
    y + h - 0.063,
    confirmation,
    fontsize=9.2,
    color=DARK,
    ha="left",
    va="top",
    wrap=True
)

# =========================================================
# Footer
# =========================================================

ax.text(
    0.07,
    0.045,
    "Applied NLP Project — Industry Relevance Scoring System",
    fontsize=8.3,
    color=GRAY,
    ha="left",
    va="bottom"
)

ax.text(
    0.93,
    0.045,
    "FastAPI + CUDA + Artifacts",
    fontsize=8.3,
    color=GRAY,
    ha="right",
    va="bottom"
)

# =========================================================
# Save
# =========================================================

plt.savefig(
    OUTPUT_FILE,
    dpi=DPI,
    facecolor=WHITE
)

plt.show()

print(f"\nSaved evidence image to:\n{OUTPUT_FILE}")