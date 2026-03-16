import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict

MODEL_PATH = "/Users/thadzy/Documents/Thadzy/CPF/npksensev2.pt"
IMAGE_PATH = "/Users/thadzy/Documents/Thadzy/CPF/test.jpg"
OUTPUT_PATH = "/Users/thadzy/Documents/Thadzy/CPF/test_result.jpg"

N_SPLIT_THRESHOLD = 8000  # px — N with mask_area >= this → N_large, else N_small

# ── 1. Load model ─────────────────────────────────────────────────────────────
model = YOLO(MODEL_PATH)

# Count detections at old conf (0.25) for comparison
old_results = model(IMAGE_PATH, verbose=False, conf=0.25)[0]
old_count = len(old_results.boxes) if old_results.boxes is not None else 0

# Run inference at new conf threshold
results = model(IMAGE_PATH, verbose=False, conf=0.5)[0]

# ── 2. Print class names ──────────────────────────────────────────────────────
print("=" * 50)
print("CLASS NAMES")
print("=" * 50)
for cls_id, cls_name in model.names.items():
    print(f"  [{cls_id}] {cls_name}")
print()

# ── 3. Collect detections & reclassify N → N_large / N_small ─────────────────
img = cv2.imread(IMAGE_PATH)
overlay = img.copy()
h, w = img.shape[:2]

# Fixed distinct BGR colors for each display label
LABEL_COLORS = {
    "N_large": (0,  210,  0),    # bright green
    "N_small": (0,  240, 240),   # yellow
    "K":       (220,  50,  0),   # blue
    "P":       (200,   0, 200),  # magenta
}
DEFAULT_COLOR = (160, 160, 160)  # grey fallback for any other class

boxes  = results.boxes
masks  = results.masks   # may be None if no detections

detections = []  # list of dicts for later reporting

if masks is not None:
    mask_data = masks.data.cpu().numpy()   # (N, H_mask, W_mask)
    for i, (box, msk) in enumerate(zip(boxes, mask_data)):
        cls_id   = int(box.cls.item())
        conf     = float(box.conf.item())
        cls_name = model.names[cls_id]

        # Resize mask to original image size
        msk_full = cv2.resize(msk, (w, h), interpolation=cv2.INTER_NEAREST)
        binary   = (msk_full > 0.5).astype(np.uint8)
        mask_area = int(binary.sum())

        # Reclassify N by mask area
        if cls_name == "N":
            label = "N_large" if mask_area >= N_SPLIT_THRESHOLD else "N_small"
        else:
            label = cls_name

        color = LABEL_COLORS.get(label, DEFAULT_COLOR)

        # Fill mask with semi-transparent color (alpha ~0.4)
        overlay[binary == 1] = color

        bbox_area = int((box.xyxy[0][2] - box.xyxy[0][0]) *
                        (box.xyxy[0][3] - box.xyxy[0][1]))
        detections.append({
            "cls_id": cls_id, "cls_name": cls_name, "label": label,
            "conf": conf, "bbox_area": bbox_area, "mask_area": mask_area,
            "binary": binary, "box": box,
        })

# Blend overlay with original image
alpha = 0.4
blended = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)
final = blended.copy()

# Re-draw bounding boxes & labels on top of blended result
for det in detections:
    color = LABEL_COLORS.get(det["label"], DEFAULT_COLOR)
    x1, y1, x2, y2 = (int(v) for v in det["box"].xyxy[0].tolist())
    cv2.rectangle(final, (x1, y1), (x2, y2), color, 2)
    label_text = f"{det['label']} {det['conf']:.2f}"
    (tw, th), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.rectangle(final, (x1, y1 - th - baseline - 4), (x1 + tw + 2, y1), color, -1)
    cv2.putText(final, label_text, (x1 + 1, y1 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

cv2.imwrite(OUTPUT_PATH, final)
print(f"Saved annotated image → {OUTPUT_PATH}\n")

# ── 4. Confidence threshold effect ───────────────────────────────────────────
new_count = len(detections)
removed   = old_count - new_count
print("=" * 50)
print("CONFIDENCE THRESHOLD EFFECT")
print("=" * 50)
print(f"  Detections at conf=0.25 : {old_count}")
print(f"  Detections at conf=0.50 : {new_count}")
print(f"  Removed (likely FP)     : {removed}")
print()

# ── 5. Per-detection report ───────────────────────────────────────────────────
print("=" * 78)
print(f"{'#':<5} {'Label':<12} {'Orig':<8} {'Conf':>6}  {'BBox Area':>10}  {'Mask Area':>10}")
print("=" * 78)
for idx, d in enumerate(detections):
    print(f"{idx:<5} {d['label']:<12} {d['cls_name']:<8} {d['conf']:>6.3f}  "
          f"{d['bbox_area']:>10,}  {d['mask_area']:>10,}")
print()

# ── 6. Summary table grouped by display label ─────────────────────────────────
summary = defaultdict(list)
for d in detections:
    summary[d["label"]].append(d["mask_area"])

print("=" * 70)
print(f"{'Label':<12} {'Count':>6}  {'Avg Mask(px)':>13}  {'Min':>8}  {'Max':>8}")
print("=" * 70)
for label, areas in sorted(summary.items()):
    areas_np = np.array(areas)
    print(f"{label:<12} {len(areas):>6}  {areas_np.mean():>13.1f}  "
          f"{areas_np.min():>8,}  {areas_np.max():>8,}")
print()

# N_large / N_small threshold check
n_large_areas = summary.get("N_large", [])
n_small_areas = summary.get("N_small", [])
print(f"  N split threshold : {N_SPLIT_THRESHOLD:,} px")
if n_large_areas:
    print(f"  N_large areas     : min={min(n_large_areas):,}  max={max(n_large_areas):,}"
          f"  avg={np.mean(n_large_areas):.0f}")
if n_small_areas:
    print(f"  N_small areas     : min={min(n_small_areas):,}  max={max(n_small_areas):,}"
          f"  avg={np.mean(n_small_areas):.0f}")
print()

# ── 7. NPK ratio ──────────────────────────────────────────────────────────────
N_large_count = len(n_large_areas)
N_small_count = len(n_small_areas)
N_count = N_large_count + N_small_count
K_count = len(summary.get("K", []))
P_count = len(summary.get("P", []))
total   = N_count + K_count + P_count

print("=" * 50)
print("NPK RATIO ESTIMATE")
print("=" * 50)
print(f"  N_large count : {N_large_count}")
print(f"  N_small count : {N_small_count}")
print(f"  N total       : {N_count}")
print(f"  K count       : {K_count}")
print(f"  P count       : {P_count}")
print(f"  Total         : {total}")
print()
if total > 0:
    print(f"  N ratio : {N_count / total * 100:.1f}%")
    print(f"  K ratio : {K_count / total * 100:.1f}%")
    print(f"  P ratio : {P_count / total * 100:.1f}%")

    nk_total = N_count + K_count
    if nk_total > 0:
        print()
        print(f"  N/(N+K) : {N_count / nk_total * 100:.1f}%")
        print(f"  K/(N+K) : {K_count / nk_total * 100:.1f}%")
else:
    print("  No granules detected.")
print()
