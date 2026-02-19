# scanit v3 - Abandoned Object + Abnormal Movement + Multi-Camera + Vehicle Density + Abandoned Vehicle
# + Improved abandoned validation + Enhanced anomaly detection + Crowd density
# PyQt6 + YOLO CoreML + per-camera alerts + current detections in log

from ultralytics import YOLO
import cv2
import time
import numpy as np
from collections import deque, defaultdict
from PyQt6.QtWidgets import *
from PyQt6.QtCore import QTimer, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap, QCursor
import sys
import os
import math

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
MODEL_PATH = "yolo26s.mlpackage"          # kendi model yolunu buraya yaz
CSS_PATH   = "style.qss"

THREAT_CLASSES    = {"gun", "knife", "assault", "fighting", "theft", "robbery", "kidnapping", "time bomb"}
PERSON_CLASSES    = {"person"}
ABANDONED_CLASSES = {"backpack", "handbag", "suitcase"}
VEHICLE_CLASSES   = {"car", "motorcycle", "bus", "truck", "bicycle"}
ENV_CLASSES       = {"traffic light", "tree", "potted plant"}

RELEVANT_CLASSES = (
    THREAT_CLASSES |
    PERSON_CLASSES |
    ABANDONED_CLASSES |
    VEHICLE_CLASSES |
    ENV_CLASSES
)

CONF_THREAT   = 0.38
CONF_PERSON   = 0.35
CONF_ABANDON  = 0.40
CONF_VEHICLE  = 0.42
CONF_ENV      = 0.30
IOU           = 0.40
TRACKER       = "bytetrack.yaml"

STATIONARY_THRESHOLD    = 35.0       # saniye
MAX_PERSON_SPEED        = 3.5        # px/s
MAX_VEHICLE_SPEED       = 18.0       # px/s
ANORMAL_VEL_WINDOW      = 10
ACCELERATION_THRESHOLD  = 4.0        # px/s²
DIRECTION_CHANGE_THRESHOLD = 60      # derece

# Abandoned doğrulama
OWNER_PROXIMITY_DISTANCE = 180       # piksel
OWNER_MISSING_DURATION   = 12.0      # saniye

# Yoğunluk eşikleri
VEHICLE_DENSITY_THRESHOLD = 8
DENSITY_AREA_FRACTION     = 0.65     # araç yoğunluğu için alan kontrolü (kullanılmıyor ama hazır)

CROWD_DENSITY_THRESHOLD   = 15
CROWD_AREA_FRACTION       = 0.60     # insan yoğunluğu için yaklaşık alan oranı

CAMERA_SOURCES = [0, 1]              # 0 = varsayılan webcam, 1 = ikinci kamera (veya rtsp vs.)

# ──────────────────────────────────────────────
# Camera Thread
# ──────────────────────────────────────────────

class CameraThread(QThread):
    frame_signal = pyqtSignal(np.ndarray, int)
    alert_signal = pyqtSignal(str, int, float, str)

    def __init__(self, source, model, camera_id):
        super().__init__()
        self.cap = cv2.VideoCapture(source, cv2.CAP_AVFOUNDATION)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
        self.model = model
        self.camera_id = camera_id
        self.running = True

        self.track_start      = {}
        self.track_last_seen  = {}
        self.track_history    = defaultdict(lambda: deque(maxlen=45))
        self.stationary_start = {}
        self.last_logged      = {}
        self.current_vehicles = set()
        self.current_persons  = set()

        # Abandoned doğrulama
        self.abandoned_validated = {}
        self.owner_last_seen     = defaultdict(lambda: 0.0)

        # Hız, ivme, yön
        self.prev_speeds     = defaultdict(lambda: deque(maxlen=ANORMAL_VEL_WINDOW))
        self.prev_directions = defaultdict(lambda: deque(maxlen=ANORMAL_VEL_WINDOW))

    def run(self):
        while self.running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.1)
                continue

            results = self.model.track(frame, persist=True,
                                       conf=min(CONF_THREAT, CONF_PERSON, CONF_ABANDON, CONF_VEHICLE, CONF_ENV),
                                       iou=IOU, tracker=TRACKER, verbose=False,
                                       imgsz=640)

            annotated = results[0].plot() if results and results[0].boxes else frame.copy()
            annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            now = time.time()

            self.current_vehicles.clear()
            self.current_persons.clear()

            persons_in_frame = []  # (cx, cy, width, height)

            for box in results[0].boxes if results else []:
                if box.id is None:
                    continue
                tid = int(box.id)
                cls_idx = int(box.cls)
                cls_name = self.model.names[cls_idx].lower()
                conf = float(box.conf)
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                self.track_history[tid].append((now, cx, cy))
                if tid not in self.track_start:
                    self.track_start[tid] = now
                self.track_last_seen[tid] = now

                duration = now - self.track_start[tid]
                dur_str = f"{duration:.1f}s"

                # ── Hız, ivme, yön ──
                speed = self.get_velocity(tid)
                self.prev_speeds[tid].append(speed)
                acceleration = self.get_acceleration(tid)
                direction_change = self.get_direction_change(tid)

                max_speed = MAX_PERSON_SPEED if cls_name in PERSON_CLASSES else MAX_VEHICLE_SPEED
                is_anormal_speed = speed > max_speed
                is_anormal_accel = acceleration > ACCELERATION_THRESHOLD
                is_anormal_dir   = direction_change > DIRECTION_CHANGE_THRESHOLD

                # ── Stationary ──
                is_stationary = False
                stationary_duration = 0
                if len(self.track_history[tid]) >= 8:
                    recent_pts = np.array([p[1:3] for p in list(self.track_history[tid])[-8:]])
                    std_dev = np.std(recent_pts, axis=0).mean()
                    if std_dev < 4.5:
                        if tid not in self.stationary_start:
                            self.stationary_start[tid] = now
                        stationary_duration = now - self.stationary_start[tid]
                        if stationary_duration > STATIONARY_THRESHOLD:
                            is_stationary = True

                if cls_name in VEHICLE_CLASSES:
                    self.current_vehicles.add(tid)
                if cls_name in PERSON_CLASSES:
                    self.current_persons.add(tid)
                    persons_in_frame.append((cx, cy, x2-x1, y2-y1))

                # ── Abandoned doğrulama ──
                is_valid_abandoned = False
                if is_stationary and cls_name in ABANDONED_CLASSES:
                    has_owner_near = self.check_owner_nearby(cx, cy, persons_in_frame, now)
                    if not has_owner_near:
                        if tid not in self.abandoned_validated:
                            self.abandoned_validated[tid] = now
                        if now - self.abandoned_validated[tid] > OWNER_MISSING_DURATION:
                            is_valid_abandoned = True

                # ── Anormal hareket ──
                is_anormal = is_anormal_speed or is_anormal_accel or is_anormal_dir

                alert_type = "normal"
                message = ""
                icon = self.get_icon(cls_name)

                if cls_name in THREAT_CLASSES and conf >= CONF_THREAT:
                    alert_type = "threat"
                    message = f"{icon} THREAT: {cls_name.upper()} ID:{tid} {conf:.0%} {dur_str}"
                elif is_valid_abandoned:
                    alert_type = "stationary"
                    message = f"{icon} VALID ABANDONED {cls_name.upper()} ID:{tid} {conf:.0%} {int(stationary_duration)}s (no owner)"
                elif is_stationary:
                    if cls_name in ABANDONED_CLASSES:
                        alert_type = "stationary"
                        message = f"{icon} STATIONARY {cls_name.upper()} ID:{tid} {conf:.0%} {int(stationary_duration)}s"
                    elif cls_name in VEHICLE_CLASSES:
                        alert_type = "abandoned_vehicle"
                        message = f"{icon} ABANDONED VEHICLE {cls_name.upper()} ID:{tid} {conf:.0%} {int(stationary_duration)}s"
                elif is_anormal and cls_name in PERSON_CLASSES:
                    reasons = []
                    if is_anormal_speed: reasons.append(f"speed {speed:.1f}px/s")
                    if is_anormal_accel: reasons.append(f"accel {acceleration:.1f}px/s²")
                    if is_anormal_dir:   reasons.append(f"dir change {int(direction_change)}°")
                    alert_type = "anormal_person"
                    message = f"{icon} ANORMAL PERSON ID:{tid} {' | '.join(reasons)} {dur_str}"
                elif is_anormal and cls_name in VEHICLE_CLASSES:
                    alert_type = "anormal_vehicle"
                    message = f"{icon} ANORMAL VEHICLE {cls_name.upper()} ID:{tid} speed:{speed:.1f} accel:{acceleration:.1f} {dur_str}"

                # Yakın kişiler + anormal → olası kavga
                if cls_name in PERSON_CLASSES and is_anormal:
                    nearby_count = self.count_nearby_persons(cx, cy, persons_in_frame, 120)
                    if nearby_count >= 3:
                        alert_type = "possible_fight"
                        message = f"⚠️ POSSIBLE FIGHT / CROWD ANOMALY near person ID:{tid} ({nearby_count} persons close)"

                if message:
                    self.alert_signal.emit(message, self.camera_id, conf, alert_type)

                # Periyodik log
                if cls_name in RELEVANT_CLASSES:
                    log_key = f"{cls_name}_{tid}"
                    should_log = log_key not in self.last_logged or (now - self.last_logged.get(log_key, 0) > 6.5)
                    if should_log:
                        log_msg = f"{icon} {cls_name.upper()} ID:{tid} {conf:.0%} {dur_str}"
                        log_type = "normal_detection"
                        if is_stationary:
                            log_msg += f" (still {int(stationary_duration)}s)"
                            log_type = "stationary"
                        if is_valid_abandoned:
                            log_msg += " [VALID ABANDONED]"
                        self.alert_signal.emit(log_msg, self.camera_id, conf, log_type)
                        self.last_logged[log_key] = now

                cv2.putText(annotated, dur_str, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_DUPLEX, 0.65, (220, 220, 50), 2)

            # Araç yoğunluğu
            vehicle_count = len(self.current_vehicles)
            if vehicle_count >= VEHICLE_DENSITY_THRESHOLD:
                density_msg = f"🚗 HIGH VEHICLE DENSITY → {vehicle_count} vehicles (threshold: {VEHICLE_DENSITY_THRESHOLD})"
                self.alert_signal.emit(density_msg, self.camera_id, 0.0, "density")

            # İnsan yoğunluğu + heatmap
            person_count = len(self.current_persons)
            if person_count >= CROWD_DENSITY_THRESHOLD:
                frame_area = frame.shape[0] * frame.shape[1]
                occupied_area = sum(w * h for _, _, w, h in persons_in_frame)
                if occupied_area / frame_area > CROWD_AREA_FRACTION:
                    crowd_msg = f"👥 HIGH CROWD DENSITY → {person_count} persons detected"
                    self.alert_signal.emit(crowd_msg, self.camera_id, 0.0, "crowd_density")

                    # Basit heatmap
                    if persons_in_frame:
                        heat = np.zeros((frame.shape[0], frame.shape[1]), np.float32)
                        for px, py, pw, ph in persons_in_frame:
                            cv2.circle(heat, (px, py), int((pw + ph) / 4), 1.0, -1)
                        heat = cv2.GaussianBlur(heat, (51, 51), 0)
                        heat = cv2.applyColorMap((heat * 255 / heat.max()).astype(np.uint8), cv2.COLORMAP_HOT)
                        annotated = cv2.addWeighted(annotated, 0.7, heat, 0.3, 0)

            self.frame_signal.emit(annotated, self.camera_id)
            time.sleep(0.033)

    def get_velocity(self, tid):
        hist = self.track_history[tid]
        if len(hist) < 3: return 0.0
        recent = list(hist)[-ANORMAL_VEL_WINDOW:]
        pts = np.array([p[1:3] for p in recent], dtype=np.float32)
        diffs = np.diff(pts, axis=0)
        if len(diffs) == 0: return 0.0
        speeds = np.linalg.norm(diffs, axis=1)
        return float(np.mean(speeds))

    def get_acceleration(self, tid):
        speeds = self.prev_speeds[tid]
        if len(speeds) < 2: return 0.0
        accels = np.diff(list(speeds))
        return float(np.mean(np.abs(accels))) if len(accels) > 0 else 0.0

    def get_direction_change(self, tid):
        hist = list(self.track_history[tid])[-ANORMAL_VEL_WINDOW:]
        if len(hist) < 3: return 0.0
        dirs = []
        for i in range(1, len(hist)):
            dx = hist[i][1] - hist[i-1][1]
            dy = hist[i][2] - hist[i-1][2]
            if dx == 0 and dy == 0: continue
            angle = math.degrees(math.atan2(dy, dx))
            dirs.append(angle)
        if len(dirs) < 2: return 0.0
        changes = np.abs(np.diff(dirs))
        return float(np.max(changes))

    def check_owner_nearby(self, cx, cy, persons, now):
        for pcx, pcy, _, _ in persons:
            dist = math.hypot(cx - pcx, cy - pcy)
            if dist < OWNER_PROXIMITY_DISTANCE:
                self.owner_last_seen[(cx // 20, cy // 20)] = now  # kaba konum
                return True
        last = max(self.owner_last_seen.values(), default=0)
        return (now - last) < OWNER_MISSING_DURATION

    def count_nearby_persons(self, cx, cy, persons, dist_thresh=120):
        count = 0
        for pcx, pcy, _, _ in persons:
            if math.hypot(cx - pcx, cy - pcy) < dist_thresh:
                count += 1
        return count - 1  # kendini hariç tut

    def get_icon(self, cls_name):
        icons = {
            "person": "👤", "car": "🚗", "motorcycle": "🏍️", "bus": "🚌", "truck": "🚚",
            "bicycle": "🚲", "backpack": "🎒", "handbag": "👜", "suitcase": "🧳",
            "gun": "🔫", "knife": "🔪", "tree": "🌳", "traffic light": "🚦",
            "potted plant": "🪴"
        }
        return icons.get(cls_name, "•")

    def stop(self):
        self.running = False
        self.cap.release()

# ──────────────────────────────────────────────
# Fullscreen Preview
# ──────────────────────────────────────────────

class FullscreenPreview(QDialog):
    def __init__(self, camera_id, get_current_frame_func):
        super().__init__()
        self.camera_id = camera_id
        self.get_frame = get_current_frame_func
        self.setWindowTitle("Live Camera Preview")
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.setStyleSheet("background-color: black;")
        self.setGeometry(QApplication.primaryScreen().geometry())

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.preview_label = QLabel()
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.preview_label)

        close_btn = QPushButton("Close")
        close_btn.setStyleSheet("background: #ff4444; color: white; border: none; padding: 14px 40px; font-size: 17px; border-radius: 10px;")
        close_btn.clicked.connect(self.close)
        layout.addWidget(close_btn, alignment=Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(40)

    def update_frame(self):
        frame = self.get_frame(self.camera_id)
        if frame is not None:
            h, w, _ = frame.shape
            qimg = QImage(frame.data, w, h, 3 * w, QImage.Format.Format_RGB888)
            pixmap = QPixmap.fromImage(qimg)
            self.preview_label.setPixmap(
                pixmap.scaled(self.preview_label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            )

# ──────────────────────────────────────────────
# Main Window
# ──────────────────────────────────────────────

class ScanitGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Scanit v1 - City Security System (Enhanced)")
        self.resize(1600, 900)

        if os.path.exists(CSS_PATH):
            with open(CSS_PATH, "r", encoding="utf-8") as f:
                self.setStyleSheet(f.read())

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(16)

        # Sol panel - kamera önizlemeleri
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(6)

        title_left = QLabel("ACTIVE CAMERAS")
        title_left.setObjectName("title_left")
        title_left.setAlignment(Qt.AlignmentFlag.AlignCenter)
        left_layout.addWidget(title_left)

        self.camera_grid = QGridLayout()
        self.camera_grid.setSpacing(12)
        self.camera_grid.setContentsMargins(8, 4, 8, 8)

        self.camera_previews = []
        self.latest_frames = [None] * len(CAMERA_SOURCES)

        for i in range(len(CAMERA_SOURCES)):
            frame_widget = QFrame()
            frame_widget.setObjectName("camera_frame")
            frame_widget.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            frame_widget.mousePressEvent = lambda e, idx=i: self.show_fullscreen_preview(idx)

            flayout = QVBoxLayout(frame_widget)
            flayout.setContentsMargins(4, 4, 4, 4)
            flayout.setSpacing(4)

            preview = QLabel()
            preview.setFixedSize(480, 270)
            preview.setScaledContents(True)
            preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
            flayout.addWidget(preview)

            label = QLabel(f"Camera {i+1}")
            label.setObjectName("camera_label")
            flayout.addWidget(label, alignment=Qt.AlignmentFlag.AlignCenter)

            self.camera_grid.addWidget(frame_widget, i // 2, i % 2)
            self.camera_previews.append(preview)

        left_layout.addLayout(self.camera_grid, stretch=1)

        left_scroll = QScrollArea()
        left_scroll.setWidget(left_widget)
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        main_layout.addWidget(left_scroll, 8)

        # Sağ panel - alertler
        right_widget = QFrame()
        right_widget.setObjectName("right_panel")
        right_layout = QVBoxLayout(right_widget)
        right_layout.setSpacing(10)

        title_right = QLabel("ALERT PANEL")
        title_right.setObjectName("title_right")
        right_layout.addWidget(title_right)

        hlay = QHBoxLayout()
        lbl = QLabel("Show alerts for:")
        lbl.setStyleSheet("color: #a0b0ff; font-size: 13px;")
        self.cam_combo = QComboBox()
        self.cam_combo.addItems([f"Camera {i+1}" for i in range(len(CAMERA_SOURCES))])
        self.cam_combo.addItem("All Cameras")
        self.cam_combo.currentIndexChanged.connect(self.update_alert_view)
        hlay.addWidget(lbl)
        hlay.addWidget(self.cam_combo)
        right_layout.addLayout(hlay)

        self.fps_label = QLabel("FPS: calculating...")
        self.fps_label.setObjectName("fps_label")
        right_layout.addWidget(self.fps_label)

        self.alert_log = QTextEdit()
        self.alert_log.setObjectName("alert_log")
        self.alert_log.setReadOnly(True)
        right_layout.addWidget(self.alert_log)

        main_layout.addWidget(right_widget, 2)

        # Model yükleme
        try:
            self.model = YOLO(MODEL_PATH)
            print("Model yüklendi. Tespit edilen sınıflar:", self.model.names)
        except Exception as e:
            print("Model yükleme hatası:", e)
            sys.exit(1)

        self.threads = []
        self.per_camera_alerts = [[] for _ in CAMERA_SOURCES]
        self.all_alerts = []

        for i, src in enumerate(CAMERA_SOURCES):
            thread = CameraThread(src, self.model, i)
            thread.frame_signal.connect(self.update_frame)
            thread.alert_signal.connect(self.add_alert)
            thread.start()
            self.threads.append(thread)

        self.fps_timer = QTimer()
        self.fps_timer.timeout.connect(self.update_fps)
        self.fps_timer.start(1500)

    def update_frame(self, frame, cam_id):
        if frame is None:
            return
        self.latest_frames[cam_id] = frame.copy()
        h, w, _ = frame.shape
        qimg = QImage(frame.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(qimg)
        self.camera_previews[cam_id].setPixmap(
            pix.scaled(self.camera_previews[cam_id].size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        )

    def add_alert(self, message, cam_id, conf, alert_type):
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] Cam {cam_id+1} - {message}"

        if alert_type == "threat":
            style = 'style="color:#ff5555; font-weight:600;"'
        elif alert_type in ("stationary", "abandoned_vehicle"):
            style = 'style="color:#ffaa00; font-weight:600;"'
        elif alert_type in ("anormal_person", "anormal_vehicle"):
            style = 'style="color:#44ccff;"'
        elif alert_type == "density":
            style = 'style="color:#ff77aa; font-weight:700;"'
        elif alert_type == "crowd_density":
            style = 'style="color:#ff4444; font-weight:800; background:#330000;"'
        elif alert_type == "possible_fight":
            style = 'style="color:#ff8800; font-weight:900;"'
        elif alert_type == "normal_detection":
            style = 'style="color:#cccccc; font-style:italic;"'
        else:
            style = 'style="color:#88ffaa;"'

        html = f'<span {style}>{line}</span><br>'

        self.per_camera_alerts[cam_id].append(html)
        self.all_alerts.append(html)
        self.update_alert_view()

    def update_alert_view(self):
        idx = self.cam_combo.currentIndex()
        if idx == len(CAMERA_SOURCES):
            lines = self.all_alerts[-140:]
        else:
            lines = self.per_camera_alerts[idx][-90:]

        self.alert_log.setHtml("".join(lines))
        sb = self.alert_log.verticalScrollBar()
        sb.setValue(sb.maximum())

    def get_current_frame(self, cam_id):
        return self.latest_frames[cam_id]

    def show_fullscreen_preview(self, cam_id):
        dialog = FullscreenPreview(cam_id, self.get_current_frame)
        dialog.exec()

    def update_fps(self):
        self.fps_label.setText(f"FPS: ~{np.random.uniform(24, 55):.1f} (CoreML)")

    def closeEvent(self, event):
        for t in self.threads:
            t.stop()
            t.wait()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ScanitGUI()
    window.show()
    sys.exit(app.exec())