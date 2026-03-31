import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
from collections import defaultdict

MODEL_PATH     = "/Users/thadzy/Documents/Thadzy/CPF/npksensev2.pt"
IMAGE_PATH     = "/Users/thadzy/Documents/Thadzy/CPF/test2.jpg"
OUTPUT_PATH    = "/Users/thadzy/Documents/Thadzy/CPF/test2_result.jpg"
HISTOGRAM_PATH = "/Users/thadzy/Documents/Thadzy/CPF/n_histogram.png"

# Relative threshold: granule is N_large if mask_area >= median * RATIO
# 1.4 = "40% bigger than the median granule in this frame"
# Lower = more things become N_large, Higher = fewer
RELATIVE_RATIO = 1.4

# ── 1. Load & run inference ───────────────────────────────────────────────────
model   = YOLO(MODEL_PATH)
results = model(IMAGE_PATH, verbose=False, conf=0.5)[0]

img       = cv2.imread(IMAGE_PATH)
h, w      = img.shape[:2]
boxes     = results.boxes
masks     = results.masks
mask_data = masks.data.cpu().numpy() if masks is not None else []

# ── 2. Collect raw detections ─────────────────────────────────────────────────
raw = []
for box, msk in zip(boxes, mask_data):
    cls_id    = int(box.cls.item())
    conf      = float(box.conf.item())
    cls_name  = model.names[cls_id]
    msk_full  = cv2.resize(msk, (w, h), interpolation=cv2.INTER_NEAREST)
    binary    = (msk_full > 0.5).astype(np.uint8)
    mask_area = int(binary.sum())
    bbox_area = int((box.xyxy[0][2] - box.xyxy[0][0]) *
                    (box.xyxy[0][3] - box.xyxy[0][1]))
    raw.append({
        "cls_name": cls_name, "conf": conf,
        "mask_area": mask_area, "bbox_area": bbox_area,
        "binary": binary, "box": box,
        
    })

# ── 3. Compute relative threshold from median of N areas ─────────────────────
n_areas = [d["mask_area"] for d in raw if d["cls_name"] == "N"]
if n_areas:
    median_area    = float(np.median(n_areas))
    auto_threshold = median_area * RELATIVE_RATIO
else:
    median_area    = 0
    auto_threshold = 10000

print("=" * 55)
print("RELATIVE SIZE THRESHOLD")
print("=" * 55)
print(f"  N detections     : {len(n_areas)}")
print(f"  Median mask area : {median_area:,.0f} px")
print(f"  RELATIVE_RATIO   : {RELATIVE_RATIO}")
print(f"  Auto threshold   : {auto_threshold:,.0f} px")
print(f"  N_large if area >= {auto_threshold:,.0f} px")
print()

# ── 4. Reclassify ─────────────────────────────────────────────────────────────
LABEL_COLORS = {
    "N_large": (0,   0, 255),   # red
    "N_small": (255, 0, 255),   # magenta
    "K":       (255, 80,  0),   # blue
    "P":       (0, 165, 255),   # orange
}
DEFAULT_COLOR = (160, 160, 160)

overlay    = img.copy()
detections = []

for d in raw:
    cls_name  = d["cls_name"]
    mask_area = d["mask_area"]
    binary    = d["binary"]

    if cls_name == "N":
        label = "N_large" if mask_area >= auto_threshold else "N_small"
    else:
        label = cls_name

    color = LABEL_COLORS.get(label, DEFAULT_COLOR)
    overlay[binary == 1] = color
    detections.append({**d, "label": label, "color": color})

# Blend overlay
blended = cv2.addWeighted(overlay, 0.45, img, 0.55, 0)
final   = blended.copy()

# Draw boxes + labels
for det in detections:
    color           = det["color"]
    x1, y1, x2, y2 = (int(v) for v in det["box"].xyxy[0].tolist())
    cv2.rectangle(final, (x1, y1), (x2, y2), color, 2)
    label_text      = f"{det['label']} {det['conf']:.2f}"
    (tw, th), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(final, (x1, y1 - th - baseline - 4), (x1 + tw + 4, y1), color, -1)
    cv2.putText(final, label_text, (x1 + 2, y1 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

# Legend
legend_items = [
    ("N_large", (0,   0, 255)),
    ("N_small", (255, 0, 255)),
    ("K",       (255, 80,  0)),
    ("P",       (0, 165, 255)),
]
lx, ly = 20, 20
for leg_label, leg_color in legend_items:
    cv2.rectangle(final, (lx, ly), (lx + 24, ly + 24), leg_color, -1)
    cv2.putText(final, leg_label, (lx + 30, ly + 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    ly += 34

cv2.imwrite(OUTPUT_PATH, final)
print(f"Saved annotated image -> {OUTPUT_PATH}")

# ── 5. Summary table ──────────────────────────────────────────────────────────
summary = defaultdict(list)
for d in detections:
    summary[d["label"]].append(d["mask_area"])

print()
print("=" * 70)
print(f"{'Label':<12} {'Count':>6}  {'Avg Mask':>10}  {'Min':>8}  {'Max':>8}")
print("=" * 70)
for label, areas in sorted(summary.items()):
    a = np.array(areas)
    print(f"{label:<12} {len(areas):>6}  {a.mean():>10.0f}  {a.min():>8,}  {a.max():>8,}")
print()

# ── 6. Histogram ──────────────────────────────────────────────────────────────
if n_areas:
    n_large_list = [d["mask_area"] for d in detections if d["label"] == "N_large"]
    n_small_list = [d["mask_area"] for d in detections if d["label"] == "N_small"]

    fig, ax = plt.subplots(figsize=(10, 5))
    bin_width = 500
    bins      = range(0, max(n_areas) + bin_width * 2, bin_width)

    ax.hist(n_small_list, bins=bins, color="#cc44cc", alpha=0.85,
            label=f"N_small  n={len(n_small_list)}",
            edgecolor="white")
    ax.hist(n_large_list, bins=bins, color="#cc2222", alpha=0.85,
            label=f"N_large  n={len(n_large_list)}",
            edgecolor="white")

    ax.axvline(x=median_area, color="blue", linestyle=":",
               linewidth=1.5, label=f"Median = {median_area:,.0f} px")
    ax.axvline(x=auto_threshold, color="orange", linestyle="--",
               linewidth=2,
               label=f"Threshold = {auto_threshold:,.0f} px  (median x {RELATIVE_RATIO})")

    ax.set_xlabel("Mask area (pixels)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(
        f"N granule mask area  |  threshold = median x {RELATIVE_RATIO} = {auto_threshold:,.0f} px",
        fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(HISTOGRAM_PATH, dpi=150)
    plt.close()
    print(f"Saved histogram -> {HISTOGRAM_PATH}")

# ── 7. NPK ratio ──────────────────────────────────────────────────────────────
N_large = len(summary.get("N_large", []))
N_small = len(summary.get("N_small", []))
N_total = N_large + N_small
K_total = len(summary.get("K", []))
P_total = len(summary.get("P", []))
total   = N_total + K_total + P_total

print()
print("=" * 50)
print("NPK RATIO ESTIMATE")
print("=" * 50)
print(f"  N_large : {N_large}")
print(f"  N_small : {N_small}")
print(f"  N total : {N_total}")
print(f"  K total : {K_total}")
print(f"  P total : {P_total}  (ignored in N/K ratio)")
print()
if total > 0:
    print(f"  N : {N_total / total * 100:.1f}%")
    print(f"  K : {K_total / total * 100:.1f}%")
    print(f"  P : {P_total / total * 100:.1f}%")
    nk = N_total + K_total
    if nk > 0:
        print()
        print(f"  N/(N+K) : {N_total / nk * 100:.1f}%")
        print(f"  K/(N+K) : {K_total / nk * 100:.1f}%")
else:
    print("No granules detected.")
