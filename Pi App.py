import os
import sys

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

# Imported before cv2 on purpose: it sets the OpenCV environment variables that
# have to be in place before a capture backend initialises.
import camera_sources

import time
import threading
import cv2
import numpy as np
import onnxruntime as ort
import serial
import serial.tools.list_ports
from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal, pyqtSlot, QMutex
from PyQt6.QtGui import QImage, QPixmap, QKeyEvent
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QComboBox, QSlider, QVBoxLayout, QHBoxLayout, QGroupBox,
    QGridLayout, QSpinBox
)

INPUT_SIZE = (320, 320)

# Requested capture size. Cameras are free to ignore this, so nothing downstream
# may assume the frames actually come back at this size.
CAPTURE_SIZE = (640, 480)

# Pan error is reported to the firmware in the pixels of a frame this wide,
# regardless of what the camera actually delivers. Without this, a 1280-wide
# camera would double err_x for the same physical offset, so the Gain and
# Deadzone sliders - and the firmware constants tuned against them - would mean
# something different on every camera.
REFERENCE_WIDTH = 640

# Choosing which subject to follow when several are in frame.
#
# The largest box wins, which is a cheap proxy for "closest person". On its own
# though, that is decided fresh every frame, and the detector's box area jitters
# a few percent frame to frame. Two people at a similar distance therefore
# overlap inside that noise and the winner alternates: measured over 300 frames
# with two subjects 6% apart in size, a plain per-frame maximum switched target
# 36 times and swung err_x by 295 px, which drags the servo back and forth
# between them. So the subject already locked has to be beaten by this margin
# before the lock moves. A genuinely closer subject still wins immediately.
TARGET_SWITCH_MARGIN = 1.20

# How far the locked subject may move between frames and still count as the
# same one, as a fraction of the frame width. Past this the lock is treated as
# lost and the largest box is taken instead.
TARGET_MATCH_DISTANCE = 0.25

# Servo travel, matching PAN_MIN_US/PAN_MAX_US in the sketch. Used only to turn
# the reported pulse width into degrees for the readout.
SERVO_MIN_US = 500
SERVO_MAX_US = 2500
SERVO_SPAN_DEG = 180.0

# The model lives next to this script, not in whatever directory the app was
# launched from.
DEFAULT_MODEL_PATH = os.path.join(APP_DIR, "yolov8n.onnx")

# ONNX Runtime threads. Inference is ~95% of the per-frame cost, so this is the
# one knob that matters for throughput. One core is left for frame capture and
# the GUI, which on a 4-core Pi is the difference between a responsive window
# and a stalled one. Gains past 4 threads are marginal (measured 12.1 ms at 3
# threads vs 11.2 ms at 4 on an 8-core x86), so it is capped there.
INFERENCE_THREADS = max(1, min(4, (os.cpu_count() or 2) - 1))

# OpenCV's own thread pool competes with ONNX Runtime for the same cores. The
# per-frame OpenCV work here (one resize, one border, a few draws) is about
# 1 ms, so it does not need the whole machine.
cv2.setNumThreads(2)

def letterbox(img, new_shape=INPUT_SIZE, color=(114, 114, 114)):
    shape = img.shape[:2]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, (dw, dh)


class VideoTrackerThread(QThread):
    frame_ready = pyqtSignal(np.ndarray)
    stats_ready = pyqtSignal(float, float, int, float, int)
    error_signal = pyqtSignal(str)
    camera_ready = pyqtSignal(int, int)

    def __init__(self, model_path=None, camera_index=0, camera_label=None,
                 serial_conn=None, serial_mutex=None):
        super().__init__()
        self.model_path = model_path or DEFAULT_MODEL_PATH
        self.camera_index = camera_index
        self.camera_label = camera_label or f"Camera {camera_index}"
        self.serial_conn = serial_conn
        self.serial_mutex = serial_mutex
        self.running = False
        # Set by request_stop() so a stop asked for during start-up (opening a
        # camera and loading the model both take a moment) is still honoured.
        self.abort_requested = False
        self.auto_track_enabled = False

        # Newest captured frame, published by the capture thread.
        self._frame_lock = threading.Lock()
        self._latest_frame = None
        self._latest_seq = 0
        self._capture_count = 0

        # Centre of the subject currently locked, in frame pixels, or None.
        # Touched only by the capture/inference loop.
        self._locked_center = None

        # Live sensitivity parameters
        self.conf_threshold = 0.45
        self.iou_threshold = 0.5
        self.kp = 0.12
        self.deadzone = 18
        self.max_step = 16.0  # Max movement per update, in microseconds

    def set_serial(self, serial_conn):
        """Swap in the current serial connection while the thread is running."""
        if self.serial_mutex:
            self.serial_mutex.lock()
        try:
            self.serial_conn = serial_conn
        finally:
            if self.serial_mutex:
                self.serial_mutex.unlock()

    def _select_target(self, detections, frame_w):
        """Choose which detection to follow out of several.

        The largest box wins, except that whichever subject is already locked
        is kept unless a rival is TARGET_SWITCH_MARGIN times bigger. That stops
        two similarly sized people trading the lock every frame while still
        handing it over the moment someone is clearly closer.
        """
        biggest = max(detections, key=lambda d: d["area"])

        if self._locked_center is None:
            return biggest

        # Find the detection that best matches where the lock was last frame.
        lx, ly = self._locked_center
        limit = frame_w * TARGET_MATCH_DISTANCE
        held = None
        held_dist = None
        for det in detections:
            x1, y1, x2, y2 = det["box"]
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            dist = ((cx - lx) ** 2 + (cy - ly) ** 2) ** 0.5
            if dist <= limit and (held_dist is None or dist < held_dist):
                held, held_dist = det, dist

        if held is None:
            # The locked subject is gone, or moved too far to be the same one.
            return biggest
        if biggest["area"] > held["area"] * TARGET_SWITCH_MARGIN:
            return biggest
        return held

    def _capture_loop(self, cam):
        """Read frames continuously, keeping only the most recent one.

        Inference is far slower than capture - on a Pi it can be five to ten
        times slower - so the frames piling up behind it are worthless: acting
        on a frame from half a second ago aims the servo at where the subject
        used to be. Holding only the newest frame means inference always starts
        from current information, and the camera is never throttled down to the
        inference rate.
        """
        while self.running and not self.abort_requested:
            ret, frame = cam.read()
            if not ret:
                time.sleep(0.002)
                continue
            with self._frame_lock:
                self._latest_frame = frame
                self._latest_seq += 1
                self._capture_count += 1

    def run(self):
        cam = camera_sources.open_capture(
            self.camera_index, width=CAPTURE_SIZE[0], height=CAPTURE_SIZE[1]
        )
        if cam is None:
            self.error_signal.emit(f"Error: {self.camera_label} not accessible.")
            return

        if self.abort_requested:
            cam.release()
            return

        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = INFERENCE_THREADS
            session = ort.InferenceSession(self.model_path, sess_options=opts, providers=["CPUExecutionProvider"])
            input_name = session.get_inputs()[0].name
            output_name = session.get_outputs()[0].name
        except Exception as e:
            self.error_signal.emit(f"Model error loading {os.path.basename(self.model_path)}: {e}")
            cam.release()
            return

        if self.abort_requested:
            cam.release()
            return

        self.running = True
        pump = threading.Thread(target=self._capture_loop, args=(cam,), daemon=True)
        pump.start()

        # Frame dimensions are read from the frames themselves, because the
        # requested capture size is only a request.
        frame_w = frame_h = 0
        frame_cx = 0
        last_serial_time = time.time()
        fps_time = time.time()
        capture_mark = 0
        display_fps = 0.0
        processed_count = 0
        infer_fps = 0.0
        cmd_count = 0
        cmd_hz = 0.0
        last_seq = 0

        try:
            while self.running:
                with self._frame_lock:
                    seq = self._latest_seq
                    frame = self._latest_frame
                if frame is None or seq == last_seq:
                    # Nothing new yet. A short sleep stops this burning a core
                    # while waiting on the camera.
                    time.sleep(0.001)
                    continue
                last_seq = seq
                # The capture thread rebinds its reference at any time, and the
                # frame is drawn on below, so work on a private copy.
                frame = frame.copy()

                h, w = frame.shape[:2]
                if (w, h) != (frame_w, frame_h):
                    frame_w, frame_h = w, h
                    frame_cx = frame_w // 2
                    self.camera_ready.emit(frame_w, frame_h)

                padded_img, ratio, (dw, dh) = letterbox(frame, new_shape=INPUT_SIZE)
                blob = cv2.cvtColor(padded_img, cv2.COLOR_BGR2RGB)
                blob = blob.astype(np.float32) / 255.0
                blob = np.transpose(blob, (2, 0, 1))
                blob = np.expand_dims(blob, axis=0)

                outputs = session.run([output_name], {input_name: blob})[0]
                predictions = np.squeeze(outputs).T
                if predictions.ndim != 2 or predictions.shape[1] < 5:
                    self.error_signal.emit(
                        "Unexpected model output shape "
                        f"{np.squeeze(outputs).shape} - export yolov8n at imgsz=320."
                    )
                    break

                boxes_raw = predictions[:, :4]
                # Column 4 is COCO class 0 ("person"); columns 0-3 are the box.
                person_scores = predictions[:, 4]

                mask = person_scores >= self.conf_threshold
                boxes_raw = boxes_raw[mask]
                confidences = person_scores[mask]

                detected_boxes = []
                if len(boxes_raw) > 0:
                    x1 = boxes_raw[:, 0] - (boxes_raw[:, 2] / 2)
                    y1 = boxes_raw[:, 1] - (boxes_raw[:, 3] / 2)
                    bw = boxes_raw[:, 2]
                    bh = boxes_raw[:, 3]
                    cv_boxes = np.stack([x1, y1, bw, bh], axis=1).tolist()

                    indices = cv2.dnn.NMSBoxes(cv_boxes, confidences.tolist(), self.conf_threshold, self.iou_threshold)

                    if len(indices) > 0:
                        for idx in indices.flatten():
                            box = cv_boxes[idx]
                            orig_x1 = int(round((box[0] - dw) / ratio))
                            orig_y1 = int(round((box[1] - dh) / ratio))
                            orig_x2 = int(round((box[0] + box[2] - dw) / ratio))
                            orig_y2 = int(round((box[1] + box[3] - dh) / ratio))
                            detected_boxes.append({
                                "box": (orig_x1, orig_y1, orig_x2, orig_y2),
                                "score": float(confidences[idx]),
                                "area": (orig_x2 - orig_x1) * (orig_y2 - orig_y1)
                            })

                err_x = 0
                target = None
                if not detected_boxes:
                    # Nothing in frame, so drop the lock rather than leaving it
                    # pinned where the subject used to be.
                    self._locked_center = None
                else:
                    target = self._select_target(detected_boxes, frame_w)
                    tx1, ty1, tx2, ty2 = target["box"]
                    tcx = (tx1 + tx2) // 2
                    self._locked_center = (tcx, (ty1 + ty2) // 2)
                    err_x = int(round((tcx - frame_cx) * REFERENCE_WIDTH / frame_w))

                    # Rate-limited to 50 Hz. On a Pi the inference rate is the
                    # real limit and sits well below that, so the firmware's
                    # error filter sees updates far slower than 50 Hz - watch
                    # the Cmd/s telemetry and see the README's Pi notes.
                    now = time.time()
                    if self.auto_track_enabled and self.serial_conn and (now - last_serial_time >= 0.02):
                        if self.serial_mutex:
                            self.serial_mutex.lock()
                        try:
                            if self.serial_conn.is_open:
                                cmd = f"<T:{err_x},{self.kp:.3f},{self.deadzone},{self.max_step:.1f}>\n"
                                self.serial_conn.write(cmd.encode("utf-8"))
                                last_serial_time = now
                                cmd_count += 1
                        except Exception:
                            pass
                        finally:
                            if self.serial_mutex:
                                self.serial_mutex.unlock()

                # Center reference line
                cv2.line(frame, (frame_cx, 0), (frame_cx, frame_h), (100, 100, 100), 1)

                # Draw deadzone column, converted from reference pixels to this
                # frame's pixels so the overlay matches what the firmware ignores.
                dz = int(round(self.deadzone * frame_w / REFERENCE_WIDTH))
                cv2.rectangle(frame, (frame_cx - dz, 0), (frame_cx + dz, frame_h), (40, 40, 40), 1)

                # Draw the subjects that are not being followed first, so the
                # locked one is never hidden underneath another box.
                for det in detected_boxes:
                    if det is target:
                        continue
                    bx1, by1, bx2, by2 = det["box"]
                    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (150, 150, 150), 1)
                    cv2.putText(
                        frame,
                        f"person {int(det['score'] * 100)}%",
                        (bx1, max(14, by1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (150, 150, 150),
                        1
                    )

                if target is not None:
                    bx1, by1, bx2, by2 = target["box"]
                    # Green once the servo is actually being driven, amber while
                    # the lock is only being previewed.
                    color = (0, 255, 0) if self.auto_track_enabled else (0, 170, 255)
                    cv2.rectangle(frame, (bx1, by1), (bx2, by2), color, 3)
                    tcx, tcy = (bx1 + bx2) // 2, (by1 + by2) // 2
                    cv2.circle(frame, (tcx, tcy), 5, (0, 0, 255), -1)
                    # Vertical tick from the target centre down to the frame
                    # edge, showing what the servo is lining up on.
                    cv2.line(frame, (tcx, tcy), (tcx, frame_h), color, 1)
                    label = f"LOCK person {int(target['score'] * 100)}%"
                    if len(detected_boxes) > 1:
                        label += f"  (1 of {len(detected_boxes)})"
                    cv2.putText(
                        frame,
                        label,
                        (bx1, max(20, by1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        2
                    )

                processed_count += 1
                elapsed = time.time() - fps_time
                if elapsed >= 1.0:
                    # Camera FPS is what the capture thread actually achieved,
                    # which is no longer the same as the inference rate.
                    with self._frame_lock:
                        captured = self._capture_count
                    display_fps = (captured - capture_mark) / elapsed
                    capture_mark = captured
                    # Frames actually taken through detection. Reported in
                    # preference to 1000/t_infer because this is the rate the
                    # servo can be corrected at, overheads included.
                    infer_fps = processed_count / elapsed
                    processed_count = 0
                    cmd_hz = cmd_count / elapsed
                    cmd_count = 0
                    fps_time = time.time()

                self.stats_ready.emit(display_fps, infer_fps, err_x, cmd_hz, len(detected_boxes))
                self.frame_ready.emit(frame)
        finally:
            self.running = False
            pump.join(timeout=2.0)
            cam.release()

    def request_stop(self):
        """Ask the capture loop to finish, and return immediately.

        Deliberately does not block or terminate(). Opening a camera through
        Media Foundation can sit inside native code for a while, and killing a
        thread parked there takes the whole process down with it, so the thread
        is always left to unwind on its own.
        """
        self.abort_requested = True
        self.running = False

    def stop(self, timeout_ms=20000):
        """Request a stop and wait for the thread to unwind. For shutdown."""
        self.request_stop()
        return self.wait(timeout_ms)


class TrackerMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI Vision Pan Tracker (Horizontal)")
        self.setMinimumSize(1040, 720)

        self.serial_conn = None
        self.serial_mutex = QMutex()
        self.tracker_thread = None
        self.camera_names = {}
        # Threads that have been asked to stop but have not unwound yet. A
        # QThread garbage collected while still running crashes Qt, so a
        # reference is held until its finished signal arrives.
        self.stopping_threads = []

        # Rolling buffer of bytes read back from the Arduino, and the timer
        # that asks for a position report.
        self.serial_rx = b""
        # Counts polls that went unanswered. A sketch without the <PING>
        # handler never replies, which is the common case of "the firmware on
        # the board is not the firmware in the editor".
        self.unanswered_polls = 0
        self.position_timer = QTimer(self)
        self.position_timer.setInterval(125)
        self.position_timer.timeout.connect(self.poll_servo_position)

        self.init_ui()
        self.scan_cameras()
        self.refresh_serial_ports()
        self.update_jog_button_states(False)

        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        # Video Panel
        video_panel = QVBoxLayout()
        self.video_label = QLabel()
        self.video_label.setFixedSize(640, 480)
        self.video_label.setStyleSheet("background-color: #1a1a1a; border-radius: 6px;")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setText("Camera Feed Offline")
        video_panel.addWidget(self.video_label)
        main_layout.addLayout(video_panel, stretch=3)

        # Controls Panel
        controls_panel = QVBoxLayout()

        # 1. Hardware Connection
        conn_group = QGroupBox("Hardware Configuration")
        conn_layout = QGridLayout()

        conn_layout.addWidget(QLabel("Camera:"), 0, 0)
        self.camera_combo = QComboBox()
        self.camera_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        conn_layout.addWidget(self.camera_combo, 0, 1)

        self.btn_scan_cams = QPushButton("Scan")
        self.btn_scan_cams.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_scan_cams.clicked.connect(self.scan_cameras)
        conn_layout.addWidget(self.btn_scan_cams, 0, 2)

        conn_layout.addWidget(QLabel("Serial Port:"), 1, 0)
        self.port_combo = QComboBox()
        self.port_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        conn_layout.addWidget(self.port_combo, 1, 1)

        self.btn_refresh_ports = QPushButton("Refresh")
        self.btn_refresh_ports.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_refresh_ports.clicked.connect(self.refresh_serial_ports)
        conn_layout.addWidget(self.btn_refresh_ports, 1, 2)

        self.btn_serial_toggle = QPushButton("Connect Serial")
        self.btn_serial_toggle.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_serial_toggle.clicked.connect(self.toggle_serial_connection)
        conn_layout.addWidget(self.btn_serial_toggle, 2, 0, 1, 3)

        self.btn_camera_toggle = QPushButton("Start Camera Feed")
        self.btn_camera_toggle.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_camera_toggle.setStyleSheet("background-color: #1976d2; color: white; font-weight: bold; height: 30px;")
        self.btn_camera_toggle.clicked.connect(self.toggle_camera)
        conn_layout.addWidget(self.btn_camera_toggle, 3, 0, 1, 3)

        self.btn_track_toggle = QPushButton("Enable Auto-Tracking")
        self.btn_track_toggle.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_track_toggle.setStyleSheet("background-color: #2e7d32; color: white; font-weight: bold; height: 30px;")
        self.btn_track_toggle.setEnabled(False)
        self.btn_track_toggle.clicked.connect(self.toggle_tracking)
        conn_layout.addWidget(self.btn_track_toggle, 4, 0, 1, 3)

        conn_group.setLayout(conn_layout)
        controls_panel.addWidget(conn_group)

        # 2. Sensitivity Tuning (On the Fly)
        tuning_group = QGroupBox("Servo Sensitivity (Live Adjust)")
        tuning_layout = QGridLayout()

        # Gain (Kp)
        tuning_layout.addWidget(QLabel("Gain (Kp):"), 0, 0)
        self.slider_kp = QSlider(Qt.Orientation.Horizontal)
        self.slider_kp.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.slider_kp.setRange(2, 40)
        self.slider_kp.setValue(12)
        self.slider_kp.valueChanged.connect(self.update_kp)
        tuning_layout.addWidget(self.slider_kp, 0, 1)
        self.lbl_kp_val = QLabel("0.12")
        tuning_layout.addWidget(self.lbl_kp_val, 0, 2)

        # Max Step (Speed Limit)
        tuning_layout.addWidget(QLabel("Max Speed:"), 1, 0)
        self.slider_speed = QSlider(Qt.Orientation.Horizontal)
        self.slider_speed.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.slider_speed.setRange(5, 120)
        self.slider_speed.setValue(16)
        self.slider_speed.valueChanged.connect(self.update_speed)
        self.slider_speed.setToolTip(
            "Microseconds the servo may move per correction. With the command "
            "rate limited by inference, this is what caps pan speed: "
            "us-per-command x commands-per-second."
        )
        tuning_layout.addWidget(self.slider_speed, 1, 1)
        self.lbl_speed_val = QLabel("16 us")
        tuning_layout.addWidget(self.lbl_speed_val, 1, 2)

        # Deadzone
        tuning_layout.addWidget(QLabel("Deadzone:"), 2, 0)
        self.slider_dz = QSlider(Qt.Orientation.Horizontal)
        self.slider_dz.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.slider_dz.setRange(5, 50)
        self.slider_dz.setValue(18)
        self.slider_dz.valueChanged.connect(self.update_deadzone)
        tuning_layout.addWidget(self.slider_dz, 2, 1)
        self.lbl_dz_val = QLabel("18 px")
        tuning_layout.addWidget(self.lbl_dz_val, 2, 2)

        tuning_group.setLayout(tuning_layout)
        controls_panel.addWidget(tuning_group)

        # 3. Horizontal Manual Pan Controls
        jog_group = QGroupBox("Manual Pan (Left/Right/Space)")
        jog_layout = QGridLayout()

        self.btn_left = QPushButton("◀ Pan Left")
        self.btn_right = QPushButton("Pan Right ▶")
        self.btn_center = QPushButton("● Center (90°)")

        for b in [self.btn_left, self.btn_right, self.btn_center]:
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self.btn_center.setStyleSheet("font-weight: bold; background-color: #455a64; color: white;")

        self.btn_left.clicked.connect(lambda: self.send_jog(-self.spin_step.value()))
        self.btn_right.clicked.connect(lambda: self.send_jog(self.spin_step.value()))
        self.btn_center.clicked.connect(self.send_home)

        jog_layout.addWidget(self.btn_left, 0, 0)
        jog_layout.addWidget(self.btn_center, 0, 1)
        jog_layout.addWidget(self.btn_right, 0, 2)

        step_layout = QHBoxLayout()
        step_layout.addWidget(QLabel("Step Size (°):"))
        self.spin_step = QSpinBox()
        self.spin_step.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.spin_step.setRange(1, 30)
        self.spin_step.setValue(5)
        step_layout.addWidget(self.spin_step)
        jog_layout.addLayout(step_layout, 1, 0, 1, 3)

        jog_group.setLayout(jog_layout)
        controls_panel.addWidget(jog_group)

        # 4. Telemetry
        telemetry_group = QGroupBox("Telemetry")
        telemetry_layout = QVBoxLayout()

        self.lbl_fps_cam = QLabel("Camera FPS: --")
        self.lbl_fps_ai = QLabel("Inference FPS: --")
        self.lbl_cmd_rate = QLabel("Servo Cmd/s: --")
        self.lbl_servo_pos = QLabel("Servo Pos: --")
        self.lbl_subjects = QLabel("Subjects: --")
        self.lbl_error = QLabel("Pan Error: 0 px")
        self.lbl_status = QLabel("Status: Standby")

        self.lbl_fps_cam.setToolTip(
            "Frames the camera delivered. The capture thread runs flat out, so "
            "this stays high even when inference is slower."
        )
        self.lbl_fps_ai.setToolTip(
            "Detections per second. This, not Camera FPS, sets how often the "
            "servo is corrected."
        )
        self.lbl_cmd_rate.setToolTip(
            "Tracking commands sent to the Arduino per second. Capped at 50, but "
            "limited in practice by the inference rate. Low values need a higher "
            "Gain or Max Speed to pan at the same effective rate."
        )

        self.lbl_subjects.setToolTip(
            "People detected this frame. The servo follows the largest box; the "
            "others are outlined in grey. The lock only moves to another person "
            "once their box is clearly bigger, so two people at a similar "
            "distance do not trade it back and forth."
        )

        telemetry_layout.addWidget(self.lbl_subjects)
        telemetry_layout.addWidget(self.lbl_fps_cam)
        telemetry_layout.addWidget(self.lbl_fps_ai)
        self.lbl_servo_pos.setToolTip(
            "Pulse width the firmware reports it is holding, read back over "
            "serial. AT MIN/AT MAX means the firmware clamped the command; if "
            "the servo stops moving while this still reads in range, the servo "
            "has hit its own mechanical stop."
        )

        telemetry_layout.addWidget(self.lbl_cmd_rate)
        telemetry_layout.addWidget(self.lbl_servo_pos)
        telemetry_layout.addWidget(self.lbl_error)
        telemetry_layout.addWidget(self.lbl_status)

        telemetry_group.setLayout(telemetry_layout)
        controls_panel.addWidget(telemetry_group)

        controls_panel.addStretch()
        main_layout.addLayout(controls_panel, stretch=1)

    def scan_cameras(self):
        """Probe camera indices and list each one under its OS device name."""
        previous = self.camera_combo.currentText()
        self.camera_combo.clear()
        self.lbl_status.setText("Scanning cameras...")
        QApplication.processEvents()

        names, authoritative = camera_sources.enumerate_cameras()
        if authoritative:
            # The OS already told us exactly which cameras exist, so there is
            # no need to claim and release each one to find out.
            working = sorted(names)
        else:
            working = []
            for idx in range(6):
                cap = camera_sources.open_capture(idx, purpose="scan")
                if cap is None:
                    continue
                ret, _ = cap.read()
                cap.release()
                if ret:
                    working.append(idx)
            names = camera_sources.list_camera_names(working)

        self.camera_names = names

        for idx in working:
            label = camera_sources.describe_camera(idx, names)
            self.camera_combo.addItem(label, idx)
            self.camera_combo.setItemData(
                self.camera_combo.count() - 1,
                f"{label} - OpenCV index {idx}",
                Qt.ItemDataRole.ToolTipRole,
            )

        if not working:
            self.camera_combo.addItem("No cameras found", -1)
            self.lbl_status.setText("No cameras found")
            return

        # Keep the previous selection if that device is still present. Indices
        # shift when a USB camera is plugged in or removed, so the name is the
        # thing worth matching on, not the number.
        restored = self.camera_combo.findText(previous)
        if restored != -1:
            self.camera_combo.setCurrentIndex(restored)

        unnamed = [i for i in working if i not in names]
        if unnamed and sys.platform.startswith("win"):
            self.lbl_status.setText(
                f"Found {len(working)} camera(s). Install pygrabber for device names."
            )
        else:
            self.lbl_status.setText(f"Found {len(working)} camera(s)")

    def keyPressEvent(self, event: QKeyEvent):
        if not (self.serial_conn and self.serial_conn.is_open):
            super().keyPressEvent(event)
            return

        step = self.spin_step.value()
        key = event.key()

        if key == Qt.Key.Key_Left:
            self.send_jog(-step)
            event.accept()
        elif key == Qt.Key.Key_Right:
            self.send_jog(step)
            event.accept()
        elif key == Qt.Key.Key_Space:
            self.send_home()
            event.accept()
        else:
            super().keyPressEvent(event)

    def refresh_serial_ports(self):
        self.port_combo.clear()
        ports = serial.tools.list_ports.comports()
        for p in ports:
            self.port_combo.addItem(p.device)
        if self.port_combo.count() == 0:
            self.port_combo.addItem("No ports found")

    def toggle_serial_connection(self):
        if self.serial_conn and self.serial_conn.is_open:
            self.serial_mutex.lock()
            try:
                self.serial_conn.close()
            finally:
                self.serial_conn = None
                self.serial_mutex.unlock()
            if self.tracker_thread:
                self.tracker_thread.set_serial(None)

            self.btn_serial_toggle.setText("Connect Serial")
            self.btn_serial_toggle.setStyleSheet("")
            self.port_combo.setEnabled(True)
            self.btn_refresh_ports.setEnabled(True)
            self.update_jog_button_states(False)
            self.position_timer.stop()
            self.serial_rx = b""
            self.lbl_servo_pos.setText("Servo Pos: --")
            self.lbl_status.setText("Serial Disconnected")
        else:
            port = self.port_combo.currentText()
            if port in ("No ports found", ""):
                return
            try:
                self.serial_conn = serial.Serial(port, 115200, timeout=0.05)
                time.sleep(1.5)
                # A tracker thread started before the port was opened would
                # otherwise hold a None connection and silently send nothing.
                if self.tracker_thread:
                    self.tracker_thread.set_serial(self.serial_conn)
                self.btn_serial_toggle.setText("Disconnect Serial")
                self.btn_serial_toggle.setStyleSheet("background-color: #c62828; color: white;")
                self.port_combo.setEnabled(False)
                self.btn_refresh_ports.setEnabled(False)
                self.update_jog_button_states(True)
                self.serial_rx = b""
                self.unanswered_polls = 0
                self.position_timer.start()
                self.lbl_status.setText(f"Connected to {port}")
            except Exception as e:
                self.lbl_status.setText(f"Connection Failed: {e}")

    def poll_servo_position(self):
        """Ask the firmware where the servo is, and show the last answer.

        Request and reply are deliberately pipelined rather than waited on:
        this runs on the GUI thread, so blocking for the response would stutter
        the window. Whatever arrived since the previous tick is parsed, then a
        fresh <PING> goes out.
        """
        if not (self.serial_conn and self.serial_conn.is_open):
            return

        self.serial_mutex.lock()
        try:
            waiting = self.serial_conn.in_waiting
            if waiting:
                self.serial_rx += self.serial_conn.read(waiting)
            self.serial_conn.write(b"<PING>\n")
        except Exception:
            return
        finally:
            self.serial_mutex.unlock()

        # Keep only the most recent complete report; older ones are stale.
        reports = []
        buf = self.serial_rx
        while True:
            start = buf.find(b"<P:")
            if start == -1:
                break
            end = buf.find(b">", start)
            if end == -1:
                break
            reports.append(buf[start + 3:end])
            buf = buf[end + 1:]
        # Never let unparsable noise grow without bound.
        self.serial_rx = buf[-64:]

        if not reports:
            self.unanswered_polls += 1
            # ~2 seconds of silence at a 125 ms poll.
            if self.unanswered_polls == 16:
                self.lbl_servo_pos.setText("Servo Pos: no reply (old sketch?)")
                self.lbl_servo_pos.setToolTip(
                    "The board answered nothing to <PING>. The sketch running "
                    "on it predates the position report - re-upload "
                    "254ProjectServo.ino."
                )
            return

        self.unanswered_polls = 0

        try:
            micros_text, _, limit_text = reports[-1].decode("ascii", "ignore").partition(",")
            micros = int(micros_text)
            limit = int(limit_text) if limit_text else 0
        except ValueError:
            return

        degrees = (micros - SERVO_MIN_US) * SERVO_SPAN_DEG / (SERVO_MAX_US - SERVO_MIN_US)
        suffix = ""
        if limit < 0:
            suffix = "  AT MIN"
        elif limit > 0:
            suffix = "  AT MAX"
        self.lbl_servo_pos.setText(f"Servo Pos: {micros} us ({degrees:.0f} deg){suffix}")

    def update_jog_button_states(self, enabled):
        self.btn_left.setEnabled(enabled)
        self.btn_right.setEnabled(enabled)
        self.btn_center.setEnabled(enabled)

    def send_jog(self, d_pan):
        if self.serial_conn and self.serial_conn.is_open:
            self.serial_mutex.lock()
            try:
                self.serial_conn.write(f"<J:{d_pan}>\n".encode("utf-8"))
            finally:
                self.serial_mutex.unlock()

    def send_home(self):
        if self.serial_conn and self.serial_conn.is_open:
            self.serial_mutex.lock()
            try:
                self.serial_conn.write(b"<HOME>\n")
            finally:
                self.serial_mutex.unlock()

    def update_kp(self, val):
        real_kp = val / 100.0
        self.lbl_kp_val.setText(f"{real_kp:.2f}")
        if self.tracker_thread:
            self.tracker_thread.kp = real_kp

    def update_speed(self, val):
        self.lbl_speed_val.setText(f"{val} us")
        if self.tracker_thread:
            self.tracker_thread.max_step = float(val)

    def update_deadzone(self, val):
        self.lbl_dz_val.setText(f"{val} px")
        if self.tracker_thread:
            self.tracker_thread.deadzone = val

    def toggle_camera(self):
        if self.tracker_thread and self.tracker_thread.isRunning():
            thread = self.tracker_thread
            self.tracker_thread = None
            self.stopping_threads.append(thread)
            thread.request_stop()
            self.reset_camera_ui()
            self.lbl_status.setText("Stopping camera...")
        else:
            # A camera still unwinding may hold the device open.
            if self.stopping_threads:
                self.lbl_status.setText("Previous camera still stopping, try again shortly.")
                return

            selected_cam_idx = self.camera_combo.currentData()
            if selected_cam_idx is None or selected_cam_idx == -1:
                self.lbl_status.setText("No valid camera selected.")
                return

            # Catch the missing model here rather than letting the thread start,
            # flip the buttons, and then die with a Model error.
            if not os.path.exists(DEFAULT_MODEL_PATH):
                self.lbl_status.setText(
                    "yolov8n.onnx not found next to Pi App.py - see README step 3."
                )
                return

            self.tracker_thread = VideoTrackerThread(
                camera_index=selected_cam_idx,
                camera_label=self.camera_combo.currentText(),
                serial_conn=self.serial_conn,
                serial_mutex=self.serial_mutex
            )
            self.tracker_thread.kp = self.slider_kp.value() / 100.0
            self.tracker_thread.max_step = float(self.slider_speed.value())
            self.tracker_thread.deadzone = self.slider_dz.value()

            self.lbl_status.setText(f"Opening {self.camera_combo.currentText()}...")
            self.tracker_thread.frame_ready.connect(self.display_frame)
            self.tracker_thread.stats_ready.connect(self.update_stats)
            self.tracker_thread.camera_ready.connect(self.on_camera_ready)
            self.tracker_thread.error_signal.connect(self.lbl_status.setText)
            self.tracker_thread.finished.connect(self.on_tracker_finished)
            self.tracker_thread.start()

            self.btn_camera_toggle.setText("Stop Camera Feed")
            self.btn_camera_toggle.setStyleSheet("background-color: #b71c1c; color: white; font-weight: bold; height: 30px;")
            self.btn_track_toggle.setEnabled(True)

            self.camera_combo.setEnabled(False)
            self.btn_scan_cams.setEnabled(False)

    def reset_camera_ui(self):
        """Put the camera/tracking controls back into their idle state."""
        self.btn_camera_toggle.setText("Start Camera Feed")
        self.btn_camera_toggle.setStyleSheet("background-color: #1976d2; color: white; font-weight: bold; height: 30px;")
        self.btn_track_toggle.setEnabled(False)
        self.btn_track_toggle.setText("Enable Auto-Tracking")
        self.btn_track_toggle.setStyleSheet("background-color: #2e7d32; color: white; font-weight: bold; height: 30px;")
        self.video_label.setPixmap(QPixmap())
        self.video_label.setText("Camera Feed Offline")
        self.lbl_fps_cam.setText("Camera FPS: --")
        self.lbl_fps_ai.setText("Inference FPS: --")
        self.lbl_cmd_rate.setText("Servo Cmd/s: --")
        self.lbl_subjects.setText("Subjects: --")
        self.camera_combo.setEnabled(True)
        self.btn_scan_cams.setEnabled(True)

    @pyqtSlot()
    def on_tracker_finished(self):
        """A capture thread unwound, either on request or because it failed."""
        thread = self.sender()

        if thread in self.stopping_threads:
            self.stopping_threads.remove(thread)
            if not self.tracker_thread:
                self.lbl_status.setText("Camera stopped")
            return

        # Ended by itself, e.g. the camera never opened. The error_signal has
        # already set the status text, so only the controls need resetting.
        if thread is self.tracker_thread:
            self.tracker_thread = None
            self.reset_camera_ui()

    @pyqtSlot(int, int)
    def on_camera_ready(self, width, height):
        self.lbl_status.setText(
            f"{self.camera_combo.currentText()} - {width}x{height}"
        )

    def toggle_tracking(self):
        if not self.tracker_thread:
            return
        enabled = not self.tracker_thread.auto_track_enabled
        self.tracker_thread.auto_track_enabled = enabled

        if enabled and not (self.serial_conn and self.serial_conn.is_open):
            self.lbl_status.setText("Auto-tracking on, but no serial port connected.")

        if enabled:
            self.btn_track_toggle.setText("Disable Auto-Tracking")
            self.btn_track_toggle.setStyleSheet("background-color: #e65100; color: white; font-weight: bold; height: 30px;")
        else:
            self.btn_track_toggle.setText("Enable Auto-Tracking")
            self.btn_track_toggle.setStyleSheet("background-color: #2e7d32; color: white; font-weight: bold; height: 30px;")

    @pyqtSlot(np.ndarray)
    def display_frame(self, frame):
        rgb_frame = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        h, w, ch = rgb_frame.shape
        # QImage does not take ownership of the numpy buffer, so copy() before
        # rgb_frame goes out of scope and the memory is reused.
        q_img = QImage(rgb_frame.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(q_img)
        # Cameras may hand back something other than the requested 640x480.
        if (w, h) != (self.video_label.width(), self.video_label.height()):
            pixmap = pixmap.scaled(
                self.video_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
        self.video_label.setPixmap(pixmap)

    @pyqtSlot(float, float, int, float, int)
    def update_stats(self, cam_fps, ai_fps, err_x, cmd_hz, subjects):
        self.lbl_fps_cam.setText(f"Camera FPS: {cam_fps:.1f}")
        self.lbl_fps_ai.setText(f"Inference FPS: {ai_fps:.1f}")
        self.lbl_cmd_rate.setText(f"Servo Cmd/s: {cmd_hz:.0f}")
        self.lbl_error.setText(f"Pan Error: {err_x:+d}px")
        if subjects == 0:
            self.lbl_subjects.setText("Subjects: none")
        elif subjects == 1:
            self.lbl_subjects.setText("Subjects: 1 (locked)")
        else:
            self.lbl_subjects.setText(f"Subjects: {subjects} (locked largest)")

    def closeEvent(self, event):
        self.position_timer.stop()
        for thread in list(self.stopping_threads):
            thread.stop()
        self.stopping_threads.clear()
        if self.tracker_thread and self.tracker_thread.isRunning():
            self.tracker_thread.stop()
        if self.serial_conn and self.serial_conn.is_open:
            self.serial_conn.close()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = TrackerMainWindow()
    window.show()
    sys.exit(app.exec())
