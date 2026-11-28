import os
import csv
import time
import platform
from collections import deque
from datetime import datetime

import cv2
import numpy as np
import torch
import supervision as sv
from ultralytics import YOLO
from filterpy.kalman import KalmanFilter
from trackers import ByteTrackTracker

# ==========================================
# CONFIGURATION (SIMPLE OPTION 2 SETUP)
# ==========================================
SPLIT_SINGLE_CAM_TEST = False  # False = 2 physical cameras | True = split 1 laptop webcam
USE_CSI_CAMERAS = False        # True ONLY for MIPI CSI ribbon cameras

# Target Toggles
ENABLE_YOLO_PERSON = False      # Keep True for human safety detection (False = pure CV speed test)
DETECT_CHECKERBOARD = True     # Any-size B&W or Red/White checkerboard (no hardcoded grid)
DETECT_PINK_CUBE = True        # Small or large 3D pink cube (CIELAB shadow-invariant)

# Class IDs
CHECKERBOARD_CLS_ID = 96
PINK_CUBE_CLS_ID = 98
CLASS_NAMES = {0: "PERSON", 96: "CHECKERBOARD", 98: "PINK_CUBE"}

# CIELAB bounds for Pink Cube: (L_min, a_min, b_min) to (L_max, a_max, b_max)
PINK_LAB_LOWER = (40, 152, 0)
PINK_LAB_UPPER = (255, 255, 148)

# Model & Camera Sources
TRT_ENGINE_PATH = "yolov8n.engine"
PT_WEIGHTS_PATH = "yolov8n.pt"
INFER_IMGSZ = 480
CAM1_SOURCE = 0
CAM2_SOURCE = 1 if (USE_CSI_CAMERAS or platform.system() != "Linux") else 2

# Tracking, Prediction & Logging
FRAME_BUDGET_MS = 1000.0 / 60.0  # 16.67 ms (60 Hz target)
PATH_HORIZON_SEC = 0.50
LEAD_INTERCEPT_SEC = 0.25
MIN_MOTION_PX_PER_SEC = 18.0
REID_MATCH_THRESHOLD = 0.35
GLOBAL_MEMORY_SEC = 10.0
DISPLAY_W, DISPLAY_H = 520, 390
ENABLE_CSV_LOGGING = True

K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


# ==========================================
# 1. CAMERA & MODEL LOADERS
# ==========================================
def open_camera(source, use_csi=False, width=640, height=480, fps=30):
    if use_csi:
        gst = (
            f"nvarguscamerasrc sensor-id={source} ! "
            f"video/x-raw(memory:NVMM), width={width}, height={height}, "
            f"format=NV12, framerate={fps}/1 ! nvvidconv ! video/x-raw, format=BGRx ! "
            f"videoconvert ! video/x-raw, format=BGR ! appsink drop=1"
        )
        return cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)

    if platform.system() == "Windows":
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        return cap if cap.isOpened() else cv2.VideoCapture(source)

    cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def load_yolo(engine_path, pt_path):
    if os.path.exists(engine_path):
        return YOLO(engine_path, task="detect"), "TRT-FP16"
    return YOLO(pt_path), "PyTorch"


# ==========================================
# 2. ZERO-TRAINING DETECTORS
# ==========================================
def detect_pink_cubes(frame):
    """Detects small/shaded 3D pink cubes using CIELAB a* channel (~1 ms)."""
    h, w = frame.shape[:2]
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    mask = cv2.inRange(lab, PINK_LAB_LOWER, PINK_LAB_UPPER)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, K3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, K3)

    boxes = []
    max_area = h * w * 0.35
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 60.0 or area > max_area:
            continue
        hull_area = cv2.contourArea(cv2.convexHull(cnt))
        if hull_area < 1e-6 or (area / hull_area) < 0.72:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < 8 or bh < 8 or (min(bw, bh) / max(bw, bh)) < 0.45:
            continue
        boxes.append([float(x), float(y), float(x + bw), float(y + bh)])

    return boxes, mask


def detect_checkerboards(frame):
    """
    Scale-free Harris corner density detector for ANY size checkerboard
    (B&W or Red/White, any tile count, zero hardcoded grid parameters).
    """
    h, w = frame.shape[:2]
    # Green channel makes both B&W and Red/White checkerboards high contrast
    small_g = cv2.resize(frame[:, :, 1], (w // 2, h // 2), interpolation=cv2.INTER_AREA)

    harris = cv2.cornerHarris(np.float32(small_g), blockSize=2, ksize=3, k=0.04)
    h_max = float(harris.max())
    if h_max < 1e-6:
        return [], np.zeros((h, w), dtype=np.uint8)

    corners_bin = (harris > max(0.02 * h_max, 5e5)).astype(np.uint8) * 255
    density = cv2.blur(cv2.dilate(corners_bin, K3), (25, 25))
    cluster_small = (density > 5).astype(np.uint8) * 255

    boxes = []
    max_area = h * w * 0.55
    contours, _ = cv2.findContours(cluster_small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        sx, sy, sbw, sbh = cv2.boundingRect(cnt)
        if sbw < 11 or sbh < 11 or (sbw * sbh * 4) > max_area:
            continue
        if (min(sbw, sbh) / max(sbw, sbh)) < 0.30:
            continue

        roi_c = corners_bin[sy:sy + sbh, sx:sx + sbw]
        n_labels, _, _, centroids = cv2.connectedComponentsWithStats(roi_c)
        if (n_labels - 1) < 6:
            continue

        pts = centroids[1:]
        if ((pts[:, 0].max() - pts[:, 0].min()) / sbw) < 0.20:
            continue
        if ((pts[:, 1].max() - pts[:, 1].min()) / sbh) < 0.20:
            continue

        x1 = max(0, int((sx + pts[:, 0].min()) * 2) - 6)
        y1 = max(0, int((sy + pts[:, 1].min()) * 2) - 6)
        x2 = min(w, int((sx + pts[:, 0].max()) * 2) + 6)
        y2 = min(h, int((sy + pts[:, 1].max()) * 2) + 6)

        # Verify bimodal dark/light contrast and alternating flips in both X and Y
        roi_g = small_g[y1 // 2:max(y1 // 2 + 2, y2 // 2), x1 // 2:max(x1 // 2 + 2, x2 // 2)]
        lo, hi = float(roi_g.min()), float(roi_g.max())
        if (hi - lo) < 60.0:
            continue
        bin_roi = (roi_g > 0.5 * (lo + hi)).astype(np.int8)
        if not (0.20 <= float(bin_roi.mean()) <= 0.80):
            continue
        if np.percentile(np.sum(np.abs(np.diff(bin_roi, axis=1)), axis=1), 75) < 3:
            continue
        if np.percentile(np.sum(np.abs(np.diff(bin_roi, axis=0)), axis=0), 75) < 3:
            continue

        boxes.append([float(x1), float(y1), float(x2), float(y2)])

    mask_full = cv2.resize(cluster_small, (w, h), interpolation=cv2.INTER_NEAREST)
    return boxes, mask_full


# ==========================================
# 3. KALMAN FILTER & PATH PREDICTOR
# ==========================================
class TargetKF:
    """Dynamic-dt 2D Kalman filter with 2nd-order curved path & lead projection."""
    def __init__(self, x, y, dt=0.033):
        self.kf = KalmanFilter(dim_x=4, dim_z=2)
        self.kf.x = np.array([float(x), float(y), 0.0, 0.0], dtype=np.float64)
        self.kf.F = np.eye(4, dtype=np.float64)
        self.kf.H = np.array([[1., 0., 0., 0.], [0., 1., 0., 0.]], dtype=np.float64)
        self.kf.R = np.diag([4.0, 4.0])
        self.kf.P *= 10.0
        self.process_var = 120.0
        self.prev_pos = (float(x), float(y))
        self.prev_vel = (0.0, 0.0)
        self.accel = (0.0, 0.0)
        self.updates = 0
        self._set_dt(dt)

    def _set_dt(self, dt):
        dt = float(np.clip(dt, 0.005, 0.25))
        self.kf.F[0, 2] = dt
        self.kf.F[1, 3] = dt
        v = self.process_var
        q1, q2, q3 = 0.25 * (dt ** 4) * v, 0.50 * (dt ** 3) * v, (dt ** 2) * v
        self.kf.Q = np.array([
            [q1, 0., q2, 0.], [0., q1, 0., q2],
            [q2, 0., q3, 0.], [0., q2, 0., q3]
        ], dtype=np.float64)
        return dt

    def update(self, z_x, z_y, dt):
        dt = self._set_dt(dt)
        self.updates += 1
        if self.updates == 1:
            vx = (float(z_x) - self.prev_pos[0]) / dt
            vy = (float(z_y) - self.prev_pos[1]) / dt
            self.kf.x = np.array([float(z_x), float(z_y), vx, vy], dtype=np.float64)
            self.prev_vel = (vx, vy)
        else:
            self.kf.predict()
            self.kf.update(np.array([float(z_x), float(z_y)], dtype=np.float64))
            vx, vy = float(self.kf.x[2]), float(self.kf.x[3])
            ax = float(np.clip((vx - self.prev_vel[0]) / dt, -1200.0, 1200.0))
            ay = float(np.clip((vy - self.prev_vel[1]) / dt, -1200.0, 1200.0))
            self.accel = (0.82 * self.accel[0] + 0.18 * ax, 0.82 * self.accel[1] + 0.18 * ay)
            self.prev_vel = (vx, vy)
        self.prev_pos = (float(self.kf.x[0]), float(self.kf.x[1]))

    def get_state_and_path(self):
        cx, cy, vx, vy = map(float, self.kf.x)
        if self.updates < 2 or np.hypot(vx, vy) < MIN_MOTION_PX_PER_SEC:
            return (cx, cy, vx, vy), [], (int(cx), int(cy))

        ax, ay = self.accel
        pts = []
        for k in range(1, 16):
            t = PATH_HORIZON_SEC * (k / 15.0)
            px = int(np.clip(cx + vx * t + 0.5 * ax * t * t, -500, 3000))
            py = int(np.clip(cy + vy * t + 0.5 * ay * t * t, -500, 3000))
            pts.append((px, py))

        t_lead = LEAD_INTERCEPT_SEC
        lead = (
            int(np.clip(cx + vx * t_lead + 0.5 * ax * t_lead * t_lead, -500, 3000)),
            int(np.clip(cy + vy * t_lead + 0.5 * ay * t_lead * t_lead, -500, 3000)),
        )
        return (cx, cy, vx, vy), pts, lead


# ==========================================
# 4. GLOBAL CROSS-CAMERA ReID MANAGER
# ==========================================
class GlobalTrackManager:
    PALETTE = [
        (50, 255, 50), (255, 220, 0), (0, 230, 255),
        (255, 100, 255), (0, 140, 255), (255, 150, 80),
    ]

    def __init__(self, reid_threshold=0.35, max_memory_sec=10.0):
        self.reid_threshold = reid_threshold
        self.max_memory_sec = max_memory_sec
        self.next_gid = 1
        self.local_to_global = {}
        self.gallery = {}
        self.last_handoff_msg = "Waiting for cross-camera handoff..."
        self.last_handoff_time = 0.0

    @staticmethod
    def extract_embedding(frame, bbox):
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        if crop.shape[0] < 9 or crop.shape[1] < 9:
            return None

        ch, cw = crop.shape[:2]
        crop = crop[int(ch * 0.1):int(ch * 0.9), int(cw * 0.1):int(cw * 0.9)]
        if crop.size == 0:
            return None

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hsv[:, :, 0] = (hsv[:, :, 0].astype(np.int16) + 7) % 180
        hsv[:, :, 0][hsv[:, :, 1] < 35] = 0

        feats = []
        for strip in np.array_split(hsv, 3, axis=0):
            hist = cv2.calcHist([strip], [0, 1], None, [12, 4], [0, 180, 0, 256]).flatten()
            norm = np.linalg.norm(hist)
            if norm > 1e-6:
                hist /= norm
            feats.append(hist)

        vec = np.concatenate(feats).astype(np.float32)
        total = np.linalg.norm(vec)
        return (vec / total) if total > 1e-6 else None

    def resolve_ids(self, cam_id, frame, boxes, local_ids, class_ids, now):
        resolved = []
        active_gids = {
            self.local_to_global[(cam_id, int(lid))]
            for lid in local_ids if (cam_id, int(lid)) in self.local_to_global
        }

        for box, lid, cid in zip(boxes, local_ids, class_ids):
            lid, cid = int(lid), int(cid)
            key = (cam_id, lid)
            emb = self.extract_embedding(frame, box)

            if key in self.local_to_global:
                gid = self.local_to_global[key]
                e = self.gallery[gid]
                e["last_seen"], e["last_cam"] = now, cam_id
                if emb is not None and e["emb"] is not None:
                    upd = 0.85 * e["emb"] + 0.15 * emb
                    e["emb"] = upd / (np.linalg.norm(upd) + 1e-6)
                resolved.append((gid, e["color"], False, 0.0))
                continue

            best_gid, best_dist = None, 1.0
            if emb is not None:
                for gid, e in self.gallery.items():
                    if gid in active_gids or e["cls"] != cid or e["emb"] is None:
                        continue
                    if (now - e["last_seen"]) > self.max_memory_sec:
                        continue
                    dist = float(1.0 - np.dot(emb, e["emb"]))
                    if dist < best_dist:
                        best_dist, best_gid = dist, gid

            if best_gid is not None and best_dist < self.reid_threshold:
                prev_cam = self.gallery[best_gid]["last_cam"]
                self.local_to_global[key] = best_gid
                active_gids.add(best_gid)
                is_handoff = (prev_cam != cam_id)
                sim_pct = (1.0 - best_dist) * 100.0
                if is_handoff:
                    self.last_handoff_msg = (
                        f"HANDOFF CONFIRMED: GID {best_gid} "
                        f"(CAM {prev_cam} -> CAM {cam_id}) | Similarity: {sim_pct:.1f}%"
                    )
                    self.last_handoff_time = now
                self.gallery[best_gid]["last_seen"] = now
                self.gallery[best_gid]["last_cam"] = cam_id
                resolved.append((best_gid, self.gallery[best_gid]["color"], is_handoff, sim_pct))
            else:
                gid = self.next_gid
                self.next_gid += 1
                color = self.PALETTE[(gid - 1) % len(self.PALETTE)]
                self.gallery[gid] = {"emb": emb, "cls": cid, "last_seen": now, "last_cam": cam_id, "color": color}
                self.local_to_global[key] = gid
                active_gids.add(gid)
                resolved.append((gid, color, False, 0.0))

        return resolved


# ==========================================
# 5. CAMERA PROCESSING & RENDERING
# ==========================================
def draw_path(frame, center, path_pts, lead_pt):
    if not path_pts:
        return
    prev = center
    for i, pt in enumerate(path_pts):
        if i % 2 == 0:
            cv2.line(frame, prev, pt, (255, 220, 0), 2, cv2.LINE_AA)
        if (i + 1) % 3 == 0:
            cv2.circle(frame, pt, 3, (255, 180, 0), -1, cv2.LINE_AA)
        prev = pt

    lx, ly = lead_pt
    cv2.circle(frame, (lx, ly), 7, (255, 0, 255), 2, cv2.LINE_AA)
    cv2.line(frame, (lx - 10, ly), (lx + 10, ly), (255, 0, 255), 2, cv2.LINE_AA)
    cv2.line(frame, (lx, ly - 10), (lx, ly + 10), (255, 0, 255), 2, cv2.LINE_AA)


def process_camera(cam_id, frame, yolo_model, byte_tracker, global_mgr, kf_reg, now, dt, device, show_path):
    # Stage A: Collect all detections (YOLO Person + Harris Checkerboard + CIELAB Pink Cube)
    t_inf = time.perf_counter()
    xyxy_list, conf_list, cls_list = [], [], []

    if ENABLE_YOLO_PERSON and yolo_model is not None:
        res = yolo_model.predict(
            frame, imgsz=INFER_IMGSZ, classes=[0], conf=0.40, device=device, verbose=False
        )[0]
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy_list.extend(res.boxes.xyxy.cpu().numpy().tolist())
            conf_list.extend(res.boxes.conf.cpu().numpy().tolist())
            cls_list.extend(res.boxes.cls.int().cpu().numpy().tolist())
    infer_ms = (time.perf_counter() - t_inf) * 1000.0

    t_trk = time.perf_counter()
    cb_mask, pink_mask = None, None

    if DETECT_CHECKERBOARD:
        cb_boxes, cb_mask = detect_checkerboards(frame)
        xyxy_list.extend(cb_boxes)
        conf_list.extend([0.90] * len(cb_boxes))
        cls_list.extend([CHECKERBOARD_CLS_ID] * len(cb_boxes))

    if DETECT_PINK_CUBE:
        p_boxes, pink_mask = detect_pink_cubes(frame)
        xyxy_list.extend(p_boxes)
        conf_list.extend([0.90] * len(p_boxes))
        cls_list.extend([PINK_CUBE_CLS_ID] * len(p_boxes))

    # Stage B: Unified supervision.ByteTrack motion-predicted tracking
    if xyxy_list:
        dets = sv.Detections(
            xyxy=np.array(xyxy_list, dtype=np.float32),
            confidence=np.array(conf_list, dtype=np.float32),
            class_id=np.array(cls_list, dtype=np.int32),
        )
    else:
        dets = sv.Detections.empty()

    tracked = byte_tracker.update(dets)
    if len(tracked) > 0 and tracked.tracker_id is not None:
        tracked = tracked[tracked.tracker_id >= 0]

    # Stage C: Global Cross-Camera ReID + Kalman Path Prediction
    visible_gids, records = [], []
    if len(tracked) > 0 and tracked.tracker_id is not None:
        resolved = global_mgr.resolve_ids(
            cam_id, frame, tracked.xyxy, tracked.tracker_id, tracked.class_id, now
        )
        for box, lid, cid, (gid, color, is_handoff, sim_pct) in zip(
            tracked.xyxy, tracked.tracker_id, tracked.class_id, resolved
        ):
            x1, y1, x2, y2 = map(int, box)
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            visible_gids.append(gid)

            kf_key = (cam_id, gid)
            if kf_key not in kf_reg:
                kf_reg[kf_key] = TargetKF(cx, cy, dt=dt)
            else:
                kf_reg[kf_key].update(cx, cy, dt=dt)

            (fx, fy, vx, vy), path_pts, (lead_x, lead_y) = kf_reg[kf_key].get_state_and_path()
            cls_name = CLASS_NAMES.get(int(cid), str(cid))

            if show_path:
                draw_path(frame, (int(fx), int(fy)), path_pts, (lead_x, lead_y))

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 4 if is_handoff else 2, cv2.LINE_AA)
            cv2.circle(frame, (int(fx), int(fy)), 4, (0, 0, 255), -1, cv2.LINE_AA)

            label = f"GID:{gid} (L:{int(lid)}) {cls_name} {int(np.hypot(vx, vy))}px/s"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            cv2.rectangle(frame, (x1, max(0, y1 - th - 10)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(frame, label, (x1 + 3, max(14, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 1, cv2.LINE_AA)

            records.append({
                "cam_id": cam_id, "gid": gid, "lid": int(lid), "cls_name": cls_name,
                "cx": round(fx, 1), "cy": round(fy, 1), "vx_px_s": round(vx, 1), "vy_px_s": round(vy, 1),
                "lead_x": lead_x, "lead_y": lead_y, "is_handoff": is_handoff, "handoff_sim_pct": round(sim_pct, 1),
            })

    trk_ms = (time.perf_counter() - t_trk) * 1000.0
    cv2.rectangle(frame, (0, 0), (325, 30), (20, 20, 20), -1)
    cv2.putText(frame, f"CAM {cam_id} | GIDs: {visible_gids} | Inf: {infer_ms:.1f}ms",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    return frame, visible_gids, records, infer_ms, trk_ms, cb_mask, pink_mask


# ==========================================
# 6. MAIN LOOP
# ==========================================
def main():
    use_gpu = torch.cuda.is_available()
    device = 0 if use_gpu else "cpu"
    hw_label = f"GPU ({torch.cuda.get_device_name(0)})" if use_gpu else "CPU ONLY"

    yolo_model, backend = (load_yolo(TRT_ENGINE_PATH, PT_WEIGHTS_PATH) if ENABLE_YOLO_PERSON else (None, "CV-Only"))
    print(f"Hardware: {hw_label} | Backend: {backend} | ByteTrack + Harris Checkerboard + CIELAB Pink Cube")

    cap1 = open_camera(CAM1_SOURCE, use_csi=USE_CSI_CAMERAS)
    if not cap1.isOpened():
        print(f"ERROR: Could not open Camera 1 (source={CAM1_SOURCE}).")
        return

    cap2 = None
    if not SPLIT_SINGLE_CAM_TEST:
        cap2 = open_camera(CAM2_SOURCE, use_csi=USE_CSI_CAMERAS)
        if not cap2.isOpened():
            print(f"ERROR: Could not open Camera 2 (source={CAM2_SOURCE}).")
            cap1.release()
            return

    # One supervision.ByteTrack instance per camera for motion-predicted association & blur coasting
    bt_cam1 = ByteTrackTracker()
    bt_cam2 = ByteTrackTracker()
    global_mgr = GlobalTrackManager(REID_MATCH_THRESHOLD, GLOBAL_MEMORY_SEC)
    kf_reg = {}

    proc_win, inf_win, trk_win, dt_win = deque(maxlen=30), deque(maxlen=30), deque(maxlen=30), deque(maxlen=30)

    csv_file, csv_writer, csv_path = None, None, None
    if ENABLE_CSV_LOGGING:
        csv_path = f"cde1_handoff_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        csv_file = open(csv_path, mode="w", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            "frame_idx", "elapsed_sec", "cam_id", "gid", "lid", "class_name",
            "center_x", "center_y", "vx_px_s", "vy_px_s", "lead_x", "lead_y",
            "is_handoff", "handoff_sim_pct", "infer_ms", "trk_ms", "total_proc_ms", "live_fps", "within_60hz_budget"
        ])
        print(f"Logging telemetry to: {csv_path}")

    mode_label = "SPLIT-CAM" if SPLIT_SINGLE_CAM_TEST else "DUAL PHYSICAL CAMS"
    mask_modes = ["OFF", "CHECKER", "PINK"]
    mask_idx, show_path, frame_idx = 0, True, 0
    mask_win = "Mask Preview (CAM 1 | CAM 2)"
    t0 = prev_t = time.perf_counter()

    print("Keys: [P] Toggle Path | [M] Cycle Mask (OFF/CHECKER/PINK) | [Q] Quit")

    try:
        while True:
            now = time.perf_counter()
            dt = max(1e-4, now - prev_t)
            prev_t = now
            dt_win.append(dt)

            if SPLIT_SINGLE_CAM_TEST:
                ok, full = cap1.read()
                if not ok or full is None:
                    break
                mid = full.shape[1] // 2
                f1, f2 = full[:, :mid - 20].copy(), full[:, mid + 20:].copy()
            else:
                ok1, f1 = cap1.read()
                ok2, f2 = cap2.read()
                if not ok1 or f1 is None or not ok2 or f2 is None:
                    print(f"ERROR: Frame grab failed (Cam1={ok1}, Cam2={ok2}).")
                    break

            t_proc = time.perf_counter()
            f1, f2 = cv2.resize(f1, (DISPLAY_W, DISPLAY_H)), cv2.resize(f2, (DISPLAY_W, DISPLAY_H))

            f1, gids1, rec1, inf1, trk1, cb_m1, p_m1 = process_camera(
                1, f1, yolo_model, bt_cam1, global_mgr, kf_reg, now, dt, device, show_path
            )
            f2, gids2, rec2, inf2, trk2, cb_m2, p_m2 = process_camera(
                2, f2, yolo_model, bt_cam2, global_mgr, kf_reg, now, dt, device, show_path
            )

            proc_ms = (time.perf_counter() - t_proc) * 1000.0
            inf_ms, trk_ms = inf1 + inf2, trk1 + trk2
            proc_win.append(proc_ms)
            inf_win.append(inf_ms)
            trk_win.append(trk_ms)

            avg_proc = sum(proc_win) / len(proc_win)
            avg_inf = sum(inf_win) / len(inf_win)
            avg_trk = sum(trk_win) / len(trk_win)
            fps = len(dt_win) / max(1e-6, sum(dt_win))
            ok_60hz = avg_proc <= FRAME_BUDGET_MS

            if csv_writer is not None:
                elapsed = round(now - t0, 4)
                for r in (rec1 + rec2):
                    csv_writer.writerow([
                        frame_idx, elapsed, r["cam_id"], r["gid"], r["lid"], r["cls_name"],
                        r["cx"], r["cy"], r["vx_px_s"], r["vy_px_s"], r["lead_x"], r["lead_y"],
                        r["is_handoff"], r["handoff_sim_pct"], round(inf_ms, 2), round(trk_ms, 2),
                        round(proc_ms, 2), round(fps, 1), ok_60hz
                    ])

            divider = np.full((DISPLAY_H, 6, 3), (80, 80, 80), dtype=np.uint8)
            combined = np.hstack([f1, divider, f2])
            dash = np.full((110, combined.shape[1], 3), (25, 25, 25), dtype=np.uint8)

            b_col = (50, 255, 50) if ok_60hz else (0, 140, 255)
            h_col = (50, 255, 50) if (now - global_mgr.last_handoff_time) < 2.0 else (220, 220, 220)
            m_mode = mask_modes[mask_idx]

            cv2.putText(dash, f"MODE: {mode_label} | {hw_label} [{backend}] | Path: {'ON' if show_path else 'OFF'} | Mask: {m_mode}",
                        (15, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 220, 255), 1, cv2.LINE_AA)
            cv2.putText(dash, f"LATENCY: {proc_ms:4.1f} ms (Avg {avg_proc:4.1f}/{FRAME_BUDGET_MS:.1f} ms) | FPS: {fps:4.1f} | YOLO: {avg_inf:4.1f}ms | CV+Track: {avg_trk:4.1f}ms",
                        (15, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.48, b_col, 1, cv2.LINE_AA)
            cv2.putText(dash, global_mgr.last_handoff_msg,
                        (15, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.54, h_col, 2, cv2.LINE_AA)
            cv2.putText(dash, f"CAM 1 GIDs: {gids1}   |   CAM 2 GIDs: {gids2}   |   [P] Path  [M] Mask({m_mode})  [Q] Quit",
                        (15, 99), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (200, 200, 200), 1, cv2.LINE_AA)

            cv2.imshow("PATS II - Dual-Camera Handoff Monitor (Option 2)", np.vstack([combined, dash]))

            if m_mode == "CHECKER" and cb_m1 is not None and cb_m2 is not None:
                cv2.imshow(mask_win, np.hstack([cb_m1, np.full((DISPLAY_H, 6), 128, dtype=np.uint8), cb_m2]))
            elif m_mode == "PINK" and p_m1 is not None and p_m2 is not None:
                cv2.imshow(mask_win, np.hstack([p_m1, np.full((DISPLAY_H, 6), 128, dtype=np.uint8), p_m2]))

            frame_idx += 1
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("p"):
                show_path = not show_path
            elif key == ord("m"):
                mask_idx = (mask_idx + 1) % len(mask_modes)
                if mask_modes[mask_idx] == "OFF":
                    try:
                        cv2.destroyWindow(mask_win)
                    except cv2.error:
                        pass
    finally:
        cap1.release()
        if cap2 is not None:
            cap2.release()
        cv2.destroyAllWindows()
        if csv_file is not None:
            csv_file.close()
            print(f"Saved {frame_idx} frames to '{csv_path}'.")


if __name__ == "__main__":
    main()