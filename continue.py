import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict

# ==============================================================================
# CONFIGURATION
# ==============================================================================
MODEL_PATH  = "/Users/thadzy/Documents/Thadzy/CPF/npksensev2.pt"
VIDEO_PATH  = "/Users/thadzy/Documents/Thadzy/CPF/Test_New.mp4"
OUTPUT_PATH = "/Users/thadzy/Documents/Thadzy/CPF/Result_Test_New.mp4"

# ── Per-class confidence thresholds ───────────────────────────────────────────
# The model will use BASE_CONF for inference (must be the lowest value),
# then each class is filtered again using its own threshold below.
BASE_CONF = 0.5

CLASS_CONF = {
    "N": 0.50,
    "K": 0.50,
    "P": 0.80,
}

RELATIVE_RATIO = 1.4       # N_large if mask_area >= median * RATIO
SKIP_FRAMES    = 2          # process every Nth frame (1 = every frame)
LINE_Y_RATIO   = 0.5        # counting line position (fraction of frame height)
MAX_TRACK_DIST = 80         # max pixel distance for matching across frames

# ── ROI (Region of Interest) ──────────────────────────────────────────────────
# Option 1: Set polygon coordinates manually (recommended after first run)
#   ROI_POLYGON = [(160, 0), (460, 0), (520, 1280), (100, 1280)]
# Option 2: Set to None to open interactive selector on first frame
ROI_POLYGON = None

# How much to expand the ROI inward check (in pixels).
# This adds a buffer so granules partially outside the polygon still get counted.
ROI_PADDING = 30

# Minimum overlap ratio between detection bounding box and ROI mask.
# 0.3 means at least 30% of the bounding box must be inside the ROI.
# This is much more forgiving than the old center-point-only check.
ROI_MIN_OVERLAP = 0.3

LABEL_COLORS = {
    "N_large": (0,   0, 255),    # red
    "N_small": (255, 0, 255),    # magenta
    "K":       (255, 80,  0),    # orange
    "P":       (0, 165, 255),    # yellow-orange
}
DEFAULT_COLOR = (160, 160, 160)


# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def select_roi_polygon(frame):
    """
    Open a window for clicking points to define the ROI polygon.
    Press ENTER or 'q' to finish. Returns list of (x, y) tuples.
    """
    clone  = frame.copy()
    points = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
            cv2.circle(clone, (x, y), 5, (0, 255, 0), -1)
            if len(points) > 1:
                cv2.line(clone, points[-2], points[-1], (0, 255, 0), 2)
            cv2.imshow("Select ROI - click belt corners, press ENTER", clone)

    cv2.namedWindow("Select ROI - click belt corners, press ENTER",
                    cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Select ROI - click belt corners, press ENTER", 720, 960)
    cv2.imshow("Select ROI - click belt corners, press ENTER", clone)
    cv2.setMouseCallback("Select ROI - click belt corners, press ENTER",
                         on_mouse)

    while True:
        key = cv2.waitKey(1) & 0xFF
        if key in (13, ord('q')):
            break

    cv2.destroyAllWindows()

    if len(points) < 3:
        print("[WARNING] Less than 3 points. Using full frame as ROI.")
        h, w = frame.shape[:2]
        return [(0, 0), (w, 0), (w, h), (0, h)]

    print(f"[INFO] ROI polygon: {points}")
    return points


def build_roi_mask(polygon_pts, width, height, padding=0):
    """
    Create a binary mask where pixels inside the polygon = 255.
    If padding > 0, the polygon is dilated to be more forgiving at edges.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    pts  = np.array(polygon_pts, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [pts], 255)

    if padding > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                           (padding * 2, padding * 2))
        mask = cv2.dilate(mask, kernel, iterations=1)

    return mask


def detection_in_roi(x1, y1, x2, y2, roi_mask, min_overlap):
    """
    Check if a detection bounding box overlaps enough with the ROI.

    Instead of only checking the center point (which rejects edge granules),
    this calculates what fraction of the bounding box area falls inside the ROI.

    Returns True if overlap_ratio >= min_overlap.
    """
    if roi_mask is None:
        return True

    h, w = roi_mask.shape

    # Clamp coordinates to frame boundaries
    bx1 = max(0, x1)
    by1 = max(0, y1)
    bx2 = min(w, x2)
    by2 = min(h, y2)

    if bx2 <= bx1 or by2 <= by1:
        return False

    box_area = (bx2 - bx1) * (by2 - by1)
    if box_area == 0:
        return False

    # Count how many pixels inside the bounding box are also inside the ROI
    roi_crop     = roi_mask[by1:by2, bx1:bx2]
    inside_count = int(np.count_nonzero(roi_crop))
    overlap      = inside_count / box_area

    return overlap >= min_overlap


def match_detections(new_centers, old_centers, max_dist):
    """
    Nearest-neighbour matching between new and old detection centers.
    Returns dict: new_key -> old_key (track_id)
    """
    if not old_centers:
        return {}

    matched  = {}
    used_old = set()

    for new_key in sorted(new_centers.keys()):
        nx, ny    = new_centers[new_key]
        best_dist = max_dist
        best_old  = None

        for old_key, (ox, oy) in old_centers.items():
            if old_key in used_old:
                continue
            dist = abs(nx - ox) + abs(ny - oy)
            if dist < best_dist:
                best_dist = dist
                best_old  = old_key

        if best_old is not None:
            matched[new_key] = best_old
            used_old.add(best_old)

    return matched


# ==============================================================================
# 1. OPEN VIDEO
# ==============================================================================
model = YOLO(MODEL_PATH)
cap   = cv2.VideoCapture(VIDEO_PATH)

fps          = cap.get(cv2.CAP_PROP_FPS)
frame_w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
line_y       = int(frame_h * LINE_Y_RATIO)

print(f"Video  : {frame_w}x{frame_h}  {fps:.1f} fps  {total_frames} frames")
print(f"Output : {OUTPUT_PATH}")
print(f"Line Y : {line_y} px  (ratio={LINE_Y_RATIO})")
print()

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (frame_w, frame_h))


# ==============================================================================
# 2. SET UP ROI
# ==============================================================================
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
ret, first_frame = cap.read()
if not ret:
    raise RuntimeError("Cannot read the first frame.")

if ROI_POLYGON is None:
    print("[INFO] No ROI_POLYGON defined. Opening selector...")
    print("[INFO] Click around the conveyor belt edges generously.")
    print("[INFO] Include a little extra space beyond the belt edges.")
    ROI_POLYGON = select_roi_polygon(first_frame)

roi_mask   = build_roi_mask(ROI_POLYGON, frame_w, frame_h, padding=ROI_PADDING)
roi_pts_np = np.array(ROI_POLYGON, dtype=np.int32)


# ==============================================================================
# 3. CALIBRATE MEDIAN AREA
# ==============================================================================
calibration_areas = []
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

for _ in range(20):
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False, conf=BASE_CONF)[0]
    if results.masks is None:
        continue

    masks_data = results.masks.data.cpu().numpy()
    for box, msk in zip(results.boxes, masks_data):
        cls_name = model.names[int(box.cls.item())]
        if cls_name != "N":
            continue

        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
        if not detection_in_roi(x1, y1, x2, y2, roi_mask, ROI_MIN_OVERLAP):
            continue

        msk_full = cv2.resize(msk, (frame_w, frame_h),
                              interpolation=cv2.INTER_NEAREST)
        area = int((msk_full > 0.5).sum())
        calibration_areas.append(area)

if calibration_areas:
    median_area    = float(np.median(calibration_areas))
    auto_threshold = median_area * RELATIVE_RATIO
else:
    median_area    = 0
    auto_threshold = 10000

print(f"Calibration N samples : {len(calibration_areas)}")
print(f"Median mask area      : {median_area:,.0f} px")
print(f"N_large threshold     : {auto_threshold:,.0f} px  (median x {RELATIVE_RATIO})")
print(f"ROI padding           : {ROI_PADDING} px")
print(f"ROI min overlap       : {ROI_MIN_OVERLAP*100:.0f}%")
print()


# ==============================================================================
# 4. TRACKING STATE
# ==============================================================================
prev_centers  = {}
prev_labels   = {}
crossed_ids   = set()
next_track_id = 0
counts        = defaultdict(int)

last_display  = None    # cached frame for skipped frames


# ==============================================================================
# 5. MAIN LOOP
# ==============================================================================
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
frame_idx = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    display = frame.copy()

    # Draw ROI boundary
    cv2.polylines(display, [roi_pts_np], isClosed=True,
                  color=(0, 255, 0), thickness=1)

    # Draw counting line
    cv2.line(display, (0, line_y), (frame_w, line_y), (0, 255, 255), 2)
    cv2.putText(display, "Counting line", (10, line_y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    # ── Inference on selected frames ──────────────────────────────────────
    if frame_idx % SKIP_FRAMES == 0:
        results = model(frame, verbose=False, conf=BASE_CONF)[0]
        overlay = display.copy()

        current_centers = {}
        current_labels  = {}
        boxes_info      = []

        if results.masks is not None:
            masks_data = results.masks.data.cpu().numpy()

            for i, (box, msk) in enumerate(zip(results.boxes, masks_data)):
                cls_name = model.names[int(box.cls.item())]
                conf     = float(box.conf.item())

                # ── Per-class confidence filter ───────────────────────────
                min_conf = CLASS_CONF.get(cls_name, BASE_CONF)
                if conf < min_conf:
                    continue

                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                # ── ROI overlap filter (forgiving) ────────────────────────
                if not detection_in_roi(x1, y1, x2, y2, roi_mask,
                                        ROI_MIN_OVERLAP):
                    continue

                msk_full  = cv2.resize(msk, (frame_w, frame_h),
                                       interpolation=cv2.INTER_NEAREST)
                binary    = (msk_full > 0.5).astype(np.uint8)

                # Apply ROI to mask: zero out pixels outside the belt
                binary = cv2.bitwise_and(binary, binary,
                                         mask=(roi_mask > 0).astype(np.uint8))
                mask_area = int(binary.sum())

                # Classify N into large/small
                if cls_name == "N":
                    label = "N_large" if mask_area >= auto_threshold else "N_small"
                else:
                    label = cls_name

                color = LABEL_COLORS.get(label, DEFAULT_COLOR)
                overlay[binary == 1] = color

                current_centers[i] = (cx, cy)
                current_labels[i]  = label
                boxes_info.append((x1, y1, x2, y2, label, conf))

        # Draw boxes and labels
        for (x1, y1, x2, y2, label, conf) in boxes_info:
            color = LABEL_COLORS.get(label, DEFAULT_COLOR)
            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
            label_text = f"{label} {conf:.2f}"
            (tw, th), baseline = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(display,
                          (x1, y1 - th - baseline - 4),
                          (x1 + tw + 4, y1), color, -1)
            cv2.putText(display, label_text, (x1 + 2, y1 - baseline - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)

        # Blend mask overlay
        display = cv2.addWeighted(overlay, 0.4, display, 0.6, 0)

        # Redraw line and ROI on top
        cv2.line(display, (0, line_y), (frame_w, line_y), (0, 255, 255), 2)
        cv2.polylines(display, [roi_pts_np], isClosed=True,
                      color=(0, 255, 0), thickness=1)

        # ── Tracking ─────────────────────────────────────────────────────
        matched = match_detections(current_centers, prev_centers,
                                   MAX_TRACK_DIST)

        new_prev_centers = {}
        new_prev_labels  = {}

        for temp_id, center in current_centers.items():
            label = current_labels[temp_id]

            if temp_id in matched:
                track_id = matched[temp_id]
                prev_y   = prev_centers[track_id][1]
                curr_y   = center[1]
                if prev_y < line_y <= curr_y and track_id not in crossed_ids:
                    crossed_ids.add(track_id)
                    counts[label] += 1
            else:
                track_id = next_track_id
                next_track_id += 1

            new_prev_centers[track_id] = center
            new_prev_labels[track_id]  = label

        prev_centers = new_prev_centers
        prev_labels  = new_prev_labels

        last_display = display.copy()

    else:
        # Reuse last rendered frame to avoid flickering
        if last_display is not None:
            display = last_display.copy()

    # ── HUD ───────────────────────────────────────────────────────────────
    N_large = counts.get("N_large", 0)
    N_small = counts.get("N_small", 0)
    N_total = N_large + N_small
    K_total = counts.get("K", 0)
    P_total = counts.get("P", 0)
    grand   = N_total + K_total + P_total
    nk      = N_total + K_total

    hud_x, hud_y = 20, 20
    hud_w, hud_h = 230, 160
    cv2.rectangle(display, (hud_x - 5, hud_y - 5),
                  (hud_x + hud_w, hud_y + hud_h), (0, 0, 0), -1)
    cv2.rectangle(display, (hud_x - 5, hud_y - 5),
                  (hud_x + hud_w, hud_y + hud_h), (200, 200, 200), 1)

    hud_lines = [
        (f"N_large : {N_large}",  LABEL_COLORS["N_large"]),
        (f"N_small : {N_small}",  LABEL_COLORS["N_small"]),
        (f"K       : {K_total}",  LABEL_COLORS["K"]),
        (f"P       : {P_total}",  LABEL_COLORS["P"]),
        (f"Total   : {grand}",    (255, 255, 255)),
        (f"N/(N+K) : {N_total/nk*100:.1f}%" if nk > 0 else "N/(N+K) : --",
         (200, 200, 200)),
        (f"K/(N+K) : {K_total/nk*100:.1f}%" if nk > 0 else "K/(N+K) : --",
         (200, 200, 200)),
    ]
    for i, (text, color) in enumerate(hud_lines):
        cv2.putText(display, text, (hud_x, hud_y + 18 + i * 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    cv2.putText(display, f"frame {frame_idx}/{total_frames}",
                (frame_w - 180, frame_h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    writer.write(display)
    frame_idx += 1

    if frame_idx % 100 == 0:
        pct = frame_idx / total_frames * 100
        print(f"  [{pct:5.1f}%] frame {frame_idx}/{total_frames}  "
              f"N_large={N_large}  N_small={N_small}  "
              f"K={K_total}  P={P_total}")

cap.release()
writer.release()


# ==============================================================================
# 6. FINAL SUMMARY
# ==============================================================================
N_large = counts.get("N_large", 0)
N_small = counts.get("N_small", 0)
N_total = N_large + N_small
K_total = counts.get("K", 0)
P_total = counts.get("P", 0)
total   = N_total + K_total + P_total
nk      = N_total + K_total

print()
print("=" * 50)
print("FINAL COUNT (line crossing)")
print("=" * 50)
print(f"  N_large : {N_large}")
print(f"  N_small : {N_small}")
print(f"  N total : {N_total}")
print(f"  K total : {K_total}")
print(f"  P total : {P_total}")
print(f"  Total   : {total}")
print()
if nk > 0:
    print(f"  N/(N+K) : {N_total / nk * 100:.1f}%")
    print(f"  K/(N+K) : {K_total / nk * 100:.1f}%")
if total > 0:
    print()
    print(f"  N : {N_total / total * 100:.1f}%")
    print(f"  K : {K_total / total * 100:.1f}%")
    print(f"  P : {P_total / total * 100:.1f}%")

print()
print(f"Saved output video -> {OUTPUT_PATH}")