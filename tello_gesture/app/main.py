# -*- coding: utf-8 -*-
"""Teach the drone to listen to you: the students' app.

Three steps in one window:
  1 Teach  students show each movement to the camera, the app learns from them
  2 Test   live view of what the model understands + a short quiz (readiness check)
  3 Fly    virtual drone on screen, or the real Tello over its own Wi-Fi

Everything runs offline. Run with:  python -m tello_gesture.app
"""

from __future__ import annotations

import os
import sys
import threading
import time
import webbrowser
from collections import deque
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal, QObject
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QDialog, QDoubleSpinBox,
                               QFormLayout, QFrame, QGridLayout, QHBoxLayout, QLabel, QMainWindow,
                               QMessageBox, QProgressBar, QPushButton, QSizePolicy, QSpinBox,
                               QStackedWidget, QVBoxLayout, QWidget)

from ..commands import Action, Command
from ..logger import CsvLogger
from ..safety import SafetyEnvelope
from ..stability import LabelRule, StabilityFilter
from .texts import ICON, MOVES, NOTHING, SAFETY_REASON, T

APP_DIR = Path(os.environ.get("APPDATA", Path.home())) / "SkyTrAIner"
MIN_EXAMPLES = 20
MAX_EXAMPLES = 200
FPS = 15
RECORD_EVERY = 0.15   # seconds between kept examples: 20 examples take about 3 s on any laptop
# T.S: was "one frame in 3". On a slow laptop (ARM, a few frames a second) 20 examples took 10 s or more.
N_KEYPOINTS = 42      # 21 hand points (x, y): what the student's model learns from
# T.S: was MobileNetV2 image features (1280 numbers). The benchmark on 179 people
# (evaluation/run_benchmark.py --features landmarks) gave 99% right commands with
# keypoints against 79% with image features, so the app learns from keypoints now.
HAND_LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
              (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
              (17, 18), (18, 19), (19, 20)]

# what each card does on the drone
ACTIONS = {"up": (Action.UP, 30), "down": (Action.DOWN, 30), "forward": (Action.FORWARD, 30),
           "back": (Action.BACK, 30), "turn_left": (Action.ROTATE_CCW, 45),
           "turn_right": (Action.ROTATE_CW, 45)}

C = {"bg": "#F6F7FB", "card": "#FFFFFF", "ink": "#1D2433", "muted": "#5B6475", "accent": "#2F6FED",
     "ok": "#1E9E5A", "warn": "#E3A008", "bad": "#D93838", "line": "#DDE2EC"}

STYLE = f"""
QWidget {{ font-family: 'Segoe UI', 'Noto Sans', 'DejaVu Sans'; color: {C['ink']}; }}
QMainWindow, #root {{ background: {C['bg']}; }}
QLabel#title {{ font-size: 22px; font-weight: 600; }}
QLabel#intro {{ font-size: 15px; color: {C['muted']}; }}
QLabel#big {{ font-size: 40px; font-weight: 700; }}
QFrame#card {{ background: {C['card']}; border: 2px solid {C['line']}; border-radius: 14px; }}
QPushButton {{ font-size: 15px; padding: 10px 16px; border-radius: 10px; border: 1px solid {C['line']};
              background: {C['card']}; }}
QPushButton:hover {{ border-color: {C['accent']}; }}
QPushButton#primary {{ background: {C['accent']}; color: white; border: none; font-weight: 600; font-size: 17px; }}
QPushButton#primary:disabled {{ background: #9DB6EE; }}
QPushButton#stop {{ background: {C['bad']}; color: white; border: none; font-weight: 800; font-size: 26px; }}
QPushButton#step {{ font-size: 17px; font-weight: 600; border: none; background: transparent; color: {C['muted']}; }}
QPushButton#step:checked {{ color: {C['accent']}; border-bottom: 3px solid {C['accent']}; border-radius: 0; }}
QPushButton#rec {{ font-weight: 600; }}
QPushButton:checked {{ background: #E8F0FE; border: 2px solid {C['accent']}; font-weight: 600; }}
QPushButton#rec:pressed {{ background: {C['bad']}; color: white; }}
QProgressBar {{ border: none; background: {C['line']}; border-radius: 6px; height: 12px; text-align: center; }}
QProgressBar::chunk {{ background: {C['accent']}; border-radius: 6px; }}
"""


# ---------------------------------------------------------------- camera

class Camera:
    """Laptop camera. On Windows DirectShow opens much faster than the default."""

    def __init__(self, index=0):
        self.index, self.cap = index, None

    def open(self) -> bool:
        import cv2
        if os.environ.get("TG_FAKE_CAMERA"):
            self.cap = "fake"
            return True
        api = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        for idx in (self.index, 1, 0):
            cap = cv2.VideoCapture(idx, api)
            if cap.isOpened() and cap.read()[0]:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                self.cap = cap
                return True
            cap.release()
        return False

    def read(self):
        if self.cap == "fake":
            t = time.time()
            img = np.full((480, 640, 3), 235, np.uint8)
            x = int(320 + 120 * np.sin(t))
            img[180:300, x - 60:x + 60] = (60, 120, 220)
            return img
        if self.cap is None:
            return None
        ok, f = self.cap.read()
        return f if ok else None

    def close(self):
        if self.cap not in (None, "fake"):
            self.cap.release()
        self.cap = None


# ---------------------------------------------------------------- drone worker

class DroneLink(QObject):
    """Runs drone commands in a background thread so the window never freezes."""
    status = Signal(str, dict)   # kind, data

    def __init__(self):
        super().__init__()
        self.drone = None
        self.busy = False

    def connect_tello(self):
        def run():
            try:
                from ..drone import TelloDrone
                d = TelloDrone()
                d.connect()
                self.drone = d
                self.status.emit("connected", {"battery": d.battery()})
            except Exception as e:
                self.status.emit("no_drone", {"error": str(e)})
        threading.Thread(target=run, daemon=True).start()

    def send(self, cmd: Command):
        if self.busy or self.drone is None:
            return False
        self.busy = True

        def run():
            try:
                self.drone.execute(cmd)
                self.status.emit("done", {"cmd": str(cmd), "height": self.drone.height(),
                                          "battery": self.drone.battery()})
            except Exception as e:
                self.status.emit("drone_error", {"error": str(e), "cmd": str(cmd)})
            finally:
                self.busy = False
        threading.Thread(target=run, daemon=True).start()
        return True

    def emergency(self):
        if self.drone is not None:
            try:
                self.drone.emergency()
            except Exception:
                pass


# ---------------------------------------------------------------- widgets

def frame_to_pixmap(frame, w, h):
    import cv2
    f = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
    img = QImage(f.data, f.shape[1], f.shape[0], f.strides[0], QImage.Format_RGB888)
    return QPixmap.fromImage(img).scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)


class CameraView(QLabel):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(480, 360)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet(f"background:#11151C; border-radius:14px; color:white; font-size:16px;")
        self.overlay = ""
        self.overlay_color = QColor("white")
        self.hand = None      # 21 points (0..1) of the hand the model sees, drawn as a skeleton

    def show_frame(self, frame):
        pm = frame_to_pixmap(frame, self.width(), self.height())
        if self.hand is not None:
            # the student sees exactly what the computer reads: the points of the hand
            p = QPainter(pm)
            p.setRenderHint(QPainter.Antialiasing)
            pts = [QPointF(float(x) * pm.width(), float(y) * pm.height()) for x, y in self.hand]
            p.setPen(QPen(QColor(255, 255, 255, 200), 3))
            for a, b in HAND_LINKS:
                p.drawLine(pts[a], pts[b])
            p.setPen(Qt.NoPen); p.setBrush(QColor(C["accent"]))
            for q in pts:
                p.drawEllipse(q, 5, 5)
            p.end()
        if self.overlay:
            p = QPainter(pm)
            p.setRenderHint(QPainter.Antialiasing)
            p.fillRect(0, pm.height() - 70, pm.width(), 70, QColor(0, 0, 0, 150))
            p.setPen(self.overlay_color)
            p.setFont(QFont("Segoe UI", 24, QFont.Bold))
            p.drawText(QRectF(0, pm.height() - 70, pm.width(), 70), Qt.AlignCenter, self.overlay)
            p.end()
        self.setPixmap(pm)


class VirtualDrone(QWidget):
    """A small 3D view of the flying area: floor grid, the drone with its
    shadow, the direction it faces, and the student standing in front.
    Moves are animated so the student sees what each command does."""

    ANIM_S = 0.6

    def __init__(self, safety: SafetyEnvelope):
        super().__init__()
        self.safety = safety
        self.setMinimumSize(320, 280)
        self.flash = ""
        self.caption = ""
        self.shown = [0.0, 0.0, 0.0, 0.0]          # x, y, z, yaw on screen now
        self._from, self._t0 = list(self.shown), 0.0
        self._timer = QTimer(self); self._timer.timeout.connect(self._step)

    def animate(self):
        p = self.safety.pose
        self._from = list(self.shown)
        self._to = [p.x, p.y, p.z, p.yaw]
        # turn the short way round
        d = (self._to[3] - self._from[3] + 180) % 360 - 180
        self._to[3] = self._from[3] + d
        self._t0 = time.time()
        self._timer.start(16)

    def _step(self):
        f = min(1.0, (time.time() - self._t0) / self.ANIM_S)
        f = f * f * (3 - 2 * f)
        self.shown = [a + (b - a) * f for a, b in zip(self._from, self._to)]
        if f >= 1.0:
            self._timer.stop()
        self.update()

    def _proj(self, x, y, z):
        # oblique view: right goes right, forward goes into the screen (up and right), up goes up
        return QPointF(self._cx + (y + x * 0.45) * self._s, self._cy - x * 0.45 * self._s - z * self._s)

    def paintEvent(self, _):
        import math
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(C["card"]))
        hw = self.safety.half_width_cm
        top = self.safety.max_height_cm
        # scale so the whole room fits
        self._s = min((w - 40) / (2 * hw * 1.45), (h - 50) / (hw * 0.9 + top))
        self._cx = w / 2
        self._cy = h - 34 - hw * 0.45 * self._s      # front edge of the floor near the bottom
        P = self._proj
        # floor grid
        p.setPen(QPen(QColor(C["line"]), 1))
        n = 8
        for i in range(n + 1):
            v = -hw + 2 * hw * i / n
            p.drawLine(P(-hw, v, 0), P(hw, v, 0))
            p.drawLine(P(v, -hw, 0), P(v, hw, 0))
        # ceiling outline
        p.setPen(QPen(QColor(C["line"]), 1, Qt.DashLine))
        corners = [(-hw, -hw), (-hw, hw), (hw, hw), (hw, -hw)]
        for (a, b), (c, d) in zip(corners, corners[1:] + corners[:1]):
            p.drawLine(P(a, b, top), P(c, d, top))
        for a, b in corners:
            p.drawLine(P(a, b, 0), P(a, b, top))
        # the student, in front of the area
        st = P(-hw - 25, 0, 0)
        p.setPen(QPen(QColor(C["muted"]), 3))
        p.setBrush(QColor(C["muted"]))
        p.drawEllipse(QPointF(st.x(), st.y() - 46), 8, 8)
        p.drawLine(QPointF(st.x(), st.y() - 38), QPointF(st.x(), st.y() - 14))
        p.drawLine(QPointF(st.x(), st.y() - 14), QPointF(st.x() - 7, st.y()))
        p.drawLine(QPointF(st.x(), st.y() - 14), QPointF(st.x() + 7, st.y()))
        p.drawLine(QPointF(st.x() - 10, st.y() - 30), QPointF(st.x() + 10, st.y() - 30))
        x, y, z, yaw = self.shown
        airborne = self.safety.pose.airborne or z > 1
        col = QColor(C["accent"] if airborne else C["muted"])
        # shadow and height line
        g = P(x, y, 0)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 40))
        r = 22
        p.drawEllipse(g, r * 1.2, r * 0.45)
        d0 = P(x, y, z)
        if z > 1:
            p.setPen(QPen(QColor(C["muted"]), 1, Qt.DashLine))
            p.drawLine(g, d0)
        # drone: four arms in the floor plane of its heading, lifted to its height
        a = math.radians(yaw)
        fx, fy = math.cos(a), math.sin(a)          # forward of the drone in room coordinates
        rx, ry = -fy, fx
        arm = 22 / self._s
        pts = []
        for sf, sr in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            pts.append(P(x + (sf * fx + sr * rx) * arm, y + (sf * fy + sr * ry) * arm, z))
        p.setPen(QPen(col, 4))
        for q in pts:
            p.drawLine(d0, q)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(col.red(), col.green(), col.blue(), 80))
        for q in pts:
            p.drawEllipse(q, 11, 5)
        p.setBrush(col)
        p.drawEllipse(d0, 9, 6)
        nose = P(x + fx * arm * 2.1, y + fy * arm * 2.1, z)
        p.setPen(QPen(QColor(C["bad"]), 4))
        p.drawLine(d0, nose)
        # labels
        p.setPen(QColor(C["muted"]))
        p.setFont(QFont("Segoe UI", 10))
        p.drawText(QRectF(0, h - 22, w, 20), Qt.AlignCenter, self.caption + f"   ·   {z:.0f} cm")
        if self.flash:
            p.setPen(QColor(C["bad"]))
            p.setFont(QFont("Segoe UI", 13, QFont.Bold))
            p.drawText(QRectF(0, 6, w, 24), Qt.AlignCenter, self.flash)
        p.end()


class MoveCard(QFrame):
    def __init__(self, key, app):
        super().__init__()
        self.key, self.app = key, app
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 10)
        self.icon = QLabel(ICON[key]); self.icon.setAlignment(Qt.AlignCenter)
        self.icon.setStyleSheet("font-size:30px;")
        self.name = QLabel(); self.name.setAlignment(Qt.AlignCenter)
        self.name.setStyleSheet("font-size:16px; font-weight:600;")
        self.count = QLabel(); self.count.setAlignment(Qt.AlignCenter)
        self.count.setStyleSheet(f"color:{C['muted']}; font-size:13px;")
        self.bar = QProgressBar(); self.bar.setMaximum(MIN_EXAMPLES); self.bar.setTextVisible(False)
        self.bar.setFixedHeight(8)
        self.rec = QPushButton(); self.rec.setObjectName("rec")
        self.rec.pressed.connect(lambda: app.start_recording(key))
        self.rec.released.connect(app.stop_recording)
        self.rec.setMinimumHeight(40)
        self.clear = QPushButton("×"); self.clear.setFixedSize(40, 40)
        # T.S: with the normal 16 px side padding the × was cut down to a sliver
        self.clear.setStyleSheet("padding:0px; font-size:20px;")
        self.clear.clicked.connect(lambda: app.clear_examples(key))
        row = QHBoxLayout(); row.addWidget(self.rec, 1); row.addWidget(self.clear)
        for wdg in (self.icon, self.name, self.count, self.bar):
            lay.addWidget(wdg)
        lay.addLayout(row)

    def refresh(self, t, n, recording):
        self.name.setText(t[self.key])
        self.count.setText(t["examples"].format(n=n) if self.key != NOTHING or n else t["nothing_hint"])
        self.bar.setValue(min(n, MIN_EXAMPLES))
        self.rec.setText(t["recording"] if recording else t["hold_to_record"])
        self.clear.setToolTip(t["clear"])
        border = C["ok"] if n >= MIN_EXAMPLES else (C["warn"] if n else C["line"])
        self.setStyleSheet(f"QFrame#card {{ border-color:{border}; }}")


class ResultCard(QFrame):
    def __init__(self, key):
        super().__init__()
        self.key = key
        self.setObjectName("card")
        lay = QHBoxLayout(self)
        self.icon = QLabel(ICON[key]); self.icon.setStyleSheet("font-size:24px;")
        self.text = QLabel(); self.text.setWordWrap(True)
        lay.addWidget(self.icon); lay.addWidget(self.text, 1)

    def set(self, t, state, detail=""):
        name = t[self.key]
        msg = {"ok": t["ok_card"], "weak": t["weak_card"].format(g=detail), "missed": t["missed_card"],
               None: t["untested"], "not_taught": t["not_taught"]}[state]
        col = {"ok": C["ok"], "weak": C["bad"], "missed": C["bad"], None: C["line"], "not_taught": C["line"]}[state]
        self.text.setText(f"<b>{name}</b><br><span style='color:{C['muted']}'>{msg}</span>")
        self.setStyleSheet(f"QFrame#card {{ border-color:{col}; }}")


# ---------------------------------------------------------------- main window

class App(QMainWindow):
    def __init__(self):
        super().__init__()
        self.lang = "el" if os.environ.get("TG_LANG", "el") == "el" else "en"
        self.camera = Camera()
        self.model = None
        self.examples = {k: [] for k in MOVES + [NOTHING]}   # keypoint vectors
        self.recording = None
        self.last_feat = None
        self.quiz = None
        self.quiz_result = {}
        self.blocked = set()
        self.needs_test = True    # set after every training or settings change, cleared by the test
        self.battery = None       # last value the real drone reported
        self.pending = None       # command sent to the real drone, waiting for its answer
        self.rec_n = 0
        self.lab = None           # LabSession while a lab session runs
        self.lab_now = (None, None)
        self.safety = SafetyEnvelope(half_width_cm=200, max_height_cm=180)
        self.stability = StabilityFilter(threshold=0.7, stable_frames=4, cooldown_s=1.0,
                                         none_labels=frozenset({NOTHING}))
        self.gate = None
        self.use_gate = True
        self.mode = None          # None, "virtual", "real"
        self.link = DroneLink()
        self.link.status.connect(self.on_drone)
        self.logger = None
        self.last_cmd = ""
        self.recent = deque(maxlen=FPS)

        self.setWindowTitle("SkyTrAIner")
        self.resize(1180, 760)
        self.build()
        self.setStyleSheet(STYLE)
        self.retext()
        QTimer.singleShot(50, self.start)

    @property
    def t(self):
        return T[self.lang]

    # ------------------------------------------------------------ layout

    def build(self):
        root = QWidget(); root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root); outer.setContentsMargins(20, 14, 20, 16)

        top = QHBoxLayout()
        self.title = QLabel(); self.title.setObjectName("title")
        top.addWidget(self.title); top.addStretch(1)
        self.steps = QButtonGroup(self)
        self.step_btns = []
        for i in range(3):
            b = QPushButton(); b.setObjectName("step"); b.setCheckable(True)
            b.clicked.connect(lambda _=False, i=i: self.go(i))
            self.steps.addButton(b); self.step_btns.append(b); top.addWidget(b)
        top.addStretch(1)
        self.lang_btn = QPushButton(); self.lang_btn.clicked.connect(self.toggle_lang)
        self.teacher_btn = QPushButton("⚙"); self.teacher_btn.setFixedWidth(44)
        self.teacher_btn.clicked.connect(self.teacher_settings)
        top.addWidget(self.lang_btn); top.addWidget(self.teacher_btn)
        outer.addLayout(top)

        body = QHBoxLayout(); body.setSpacing(18)
        left = QVBoxLayout()
        self.cam = CameraView()
        self.cam.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        left.addWidget(self.cam, 1)
        self.retry_btn = QPushButton(); self.retry_btn.clicked.connect(self.start); self.retry_btn.hide()
        left.addWidget(self.retry_btn)
        body.addLayout(left, 5)

        self.pages = QStackedWidget()
        self.pages.addWidget(self.build_teach())
        self.pages.addWidget(self.build_test())
        self.pages.addWidget(self.build_fly())
        body.addWidget(self.pages, 6)
        outer.addLayout(body, 1)
        self.step_btns[0].setChecked(True)

    def build_teach(self):
        w = QWidget(); lay = QVBoxLayout(w); lay.setContentsMargins(0, 0, 0, 0)
        self.teach_intro = QLabel(); self.teach_intro.setObjectName("intro"); self.teach_intro.setWordWrap(True)
        lay.addWidget(self.teach_intro)
        grid = QGridLayout(); grid.setSpacing(10)
        self.cards = {}
        for i, k in enumerate(MOVES + [NOTHING]):
            c = MoveCard(k, self); self.cards[k] = c
            grid.addWidget(c, i // 3, i % 3)
        lay.addLayout(grid)
        self.teach_tip = QLabel(); self.teach_tip.setObjectName("intro"); self.teach_tip.setWordWrap(True)
        lay.addWidget(self.teach_tip)
        lay.addStretch(1)
        self.train_bar = QProgressBar(); self.train_bar.setTextVisible(False); self.train_bar.hide()
        self.train_msg = QLabel(); self.train_msg.setWordWrap(True); self.train_msg.setStyleSheet("font-size:15px;")
        self.train_btn = QPushButton(); self.train_btn.setObjectName("primary"); self.train_btn.setMinimumHeight(54)
        self.train_btn.clicked.connect(self.train)
        self.load_btn = QPushButton(); self.load_btn.setMinimumHeight(40)
        self.load_btn.clicked.connect(self.load_previous)
        self.load_btn.setVisible((APP_DIR / "last_model.npz").exists())
        self.load_btn.setMinimumHeight(54)
        row = QHBoxLayout(); row.addWidget(self.train_btn, 1); row.addWidget(self.load_btn, 1)
        # T.S: one row, so the cards keep their height on 768-pixel laptop screens
        lay.addWidget(self.train_msg); lay.addWidget(self.train_bar); lay.addLayout(row)
        return w

    def build_test(self):
        w = QWidget(); lay = QVBoxLayout(w); lay.setContentsMargins(0, 0, 0, 0)
        self.test_intro = QLabel(); self.test_intro.setObjectName("intro"); self.test_intro.setWordWrap(True)
        lay.addWidget(self.test_intro)
        box = QFrame(); box.setObjectName("card"); bl = QVBoxLayout(box)
        self.sees_lbl = QLabel(); self.sees_lbl.setObjectName("intro")
        self.sees = QLabel("—"); self.sees.setObjectName("big")
        self.sure_lbl = QLabel(); self.sure_lbl.setObjectName("intro")
        self.sure = QProgressBar(); self.sure.setMaximum(100); self.sure.setTextVisible(False)
        for x in (self.sees_lbl, self.sees, self.sure_lbl, self.sure):
            bl.addWidget(x)
        lay.addWidget(box)
        self.result_cards = {}
        grid = QGridLayout(); grid.setSpacing(8)
        for i, k in enumerate(MOVES + [NOTHING]):
            rc = ResultCard(k); self.result_cards[k] = rc
            grid.addWidget(rc, i // 2, i % 2)
        lay.addLayout(grid)
        lay.addStretch(1)
        self.quiz_msg = QLabel(); self.quiz_msg.setWordWrap(True); self.quiz_msg.setStyleSheet("font-size:15px;")
        self.quiz_btn = QPushButton(); self.quiz_btn.setObjectName("primary"); self.quiz_btn.setMinimumHeight(54)
        self.quiz_btn.clicked.connect(self.start_quiz)
        lay.addWidget(self.quiz_msg); lay.addWidget(self.quiz_btn)
        return w

    def build_fly(self):
        w = QWidget(); lay = QVBoxLayout(w); lay.setContentsMargins(0, 0, 0, 0)
        self.fly_intro = QLabel(); self.fly_intro.setObjectName("intro"); self.fly_intro.setWordWrap(True)
        lay.addWidget(self.fly_intro)
        modes = QHBoxLayout()
        self.virtual_btn = QPushButton(); self.virtual_btn.setCheckable(True); self.virtual_btn.setMinimumHeight(48)
        self.real_btn = QPushButton(); self.real_btn.setCheckable(True); self.real_btn.setMinimumHeight(48)
        g = QButtonGroup(self); g.addButton(self.virtual_btn); g.addButton(self.real_btn)
        self.virtual_btn.clicked.connect(lambda: self.set_mode("virtual"))
        self.real_btn.clicked.connect(lambda: self.set_mode("real"))
        modes.addWidget(self.virtual_btn); modes.addWidget(self.real_btn)
        lay.addLayout(modes)
        self.connect_box = QFrame(); self.connect_box.setObjectName("card")
        cb = QHBoxLayout(self.connect_box)
        self.connect_steps = QLabel(); self.connect_steps.setStyleSheet("font-size:14px;")
        self.connect_btn = QPushButton(); self.connect_btn.setObjectName("primary")
        self.connect_btn.clicked.connect(self.connect_drone)
        cb.addWidget(self.connect_steps, 1); cb.addWidget(self.connect_btn)
        self.connect_box.hide()
        lay.addWidget(self.connect_box)
        self.vdrone = VirtualDrone(self.safety)
        lay.addWidget(self.vdrone, 1)
        self.fly_status = QLabel(" "); self.fly_status.setWordWrap(True); self.fly_status.setStyleSheet("font-size:16px;")
        lay.addWidget(self.fly_status)
        row = QHBoxLayout()
        self.takeoff_btn = QPushButton(); self.takeoff_btn.setMinimumHeight(48)
        self.land_btn = QPushButton(); self.land_btn.setMinimumHeight(48)
        self.report_btn = QPushButton(); self.report_btn.setMinimumHeight(48)
        self.takeoff_btn.clicked.connect(lambda: self.send(Command(Action.TAKEOFF), "key"))
        self.land_btn.clicked.connect(lambda: self.send(Command(Action.LAND), "key"))
        self.report_btn.clicked.connect(self.show_report)
        for b in (self.takeoff_btn, self.land_btn, self.report_btn):
            row.addWidget(b)
        lay.addLayout(row)
        self.stop_btn = QPushButton(); self.stop_btn.setObjectName("stop"); self.stop_btn.setMinimumHeight(70)
        self.stop_btn.clicked.connect(self.emergency)
        lay.addWidget(self.stop_btn)
        return w

    def retext(self):
        t = self.t
        self.title.setText(t["app_title"])
        for b, k in zip(self.step_btns, ("step1", "step2", "step3")):
            b.setText(t[k])
        self.lang_btn.setText(t["lang"]); self.teacher_btn.setToolTip(t["teacher"])
        self.teach_intro.setText(t["teach_intro"]); self.teach_tip.setText(t["teach_tip"])
        self.train_btn.setText(t["train"])
        self.load_btn.setText(t["load_prev"])
        self.test_intro.setText(t["test_intro"]); self.sees_lbl.setText(t["sees"]); self.sure_lbl.setText(t["sure"])
        self.quiz_btn.setText(t["quiz"])
        self.fly_intro.setText(t["fly_intro"]); self.virtual_btn.setText("🖥  " + t["virtual"])
        self.real_btn.setText("🚁  " + t["real"]); self.connect_steps.setText(t["connect_steps"])
        self.connect_btn.setText(t["connect"])
        self.takeoff_btn.setText("⤒  " + t["takeoff"]); self.land_btn.setText("⤓  " + t["land"])
        self.report_btn.setText(t["what_happened"]); self.stop_btn.setText(t["stop"])
        self.retry_btn.setText(t["retry"])
        self.vdrone.caption = t["you_here"]
        self.refresh_cards()
        for k, rc in self.result_cards.items():
            r = self.quiz_result.get(k, (None, ""))
            if self.model is not None and k not in self.model.labels:
                r = ("not_taught", "")   # T.S: was saying "take the test" for moves nobody taught
            rc.set(t, *r)

    def toggle_lang(self):
        self.lang = "en" if self.lang == "el" else "el"
        self.retext()

    # ------------------------------------------------------------ start / loop

    def start(self):
        if self.gate is None:
            self.gate = self.make_gate()
        if self.gate is None:
            # without the hand detector there are no keypoints, so nothing can be learned
            self.cam.setText(self.t["hands_missing"]); self.cam.setWordWrap(True)
            self.retry_btn.show()
            return
        if not self.camera.open():
            self.cam.setText(self.t["no_camera"]); self.cam.setWordWrap(True)
            self.retry_btn.show()
            return
        self.retry_btn.hide()
        self.timer = QTimer(self); self.timer.timeout.connect(self.tick); self.timer.start(int(1000 / FPS))

    def make_gate(self):
        """The hand detector: it gives the keypoints and says if a hand is in view.
        If it cannot start we return None and start() says so."""
        try:
            from ..backbone import asset_path
            from ..handgate import MediaPipeHandGate
            return MediaPipeHandGate(asset_path("hand_landmarker.task"))
        except Exception:
            return None

    def tick(self):
        frame = self.camera.read()
        if frame is None:
            return
        import cv2
        mirrored = cv2.flip(frame, 1)
        vec, pts = self.gate.keypoints(mirrored)
        seen = vec is not None
        feat = vec if seen else np.zeros(N_KEYPOINTS, np.float32)
        self.last_feat = feat
        self.cam.hand = pts
        page = self.pages.currentIndex()
        self.cam.overlay = ""

        if self.recording:
            ex = self.examples[self.recording]
            now = time.monotonic()
            # a movement needs a hand; "nothing" also learns from frames without a hand
            if len(ex) < MAX_EXAMPLES and now - self.rec_n >= RECORD_EVERY and (seen or self.recording == NOTHING):
                ex.append(feat)
                self.rec_n = now
            self.cam.overlay = f"● {self.t[self.recording]}  {len(ex)}"
            self.cam.overlay_color = QColor(C["bad"])
            self.cards[self.recording].refresh(self.t, len(ex), True)

        elif page >= 1 and self.model is not None:
            if seen:
                label, conf, _ = self.model.predict_features(feat)
            else:
                label, conf = NOTHING, 1.0   # no hand, no keypoints: never a command
            hand = seen if self.use_gate else None
            self.recent.append((label, conf))
            if self.quiz:
                self.quiz_tick(label, conf, hand)
            elif page == 1:
                self.sees.setText(f"{ICON[label]}  {self.t[label]}")
                self.sure.setValue(int(conf * 100))
            elif page == 2 and self.mode:
                if self.lab:
                    self.lab_tick()
                self.fly_tick(label, conf, hand)
        self.cam.show_frame(frame)

    # ------------------------------------------------------------ step 1: teach

    def start_recording(self, key):
        self.recording = key
        self.rec_n = 0

    def stop_recording(self):
        k, self.recording = self.recording, None
        if k:
            self.cards[k].refresh(self.t, len(self.examples[k]), False)

    def clear_examples(self, key):
        self.examples[key] = []
        self.refresh_cards()

    def refresh_cards(self):
        for k, c in self.cards.items():
            c.refresh(self.t, len(self.examples[k]), self.recording == k)

    def ready_classes(self):
        return [k for k in MOVES if len(self.examples[k]) >= MIN_EXAMPLES]

    def train(self):
        moves = self.ready_classes()
        if len(moves) < 2 or len(self.examples[NOTHING]) < MIN_EXAMPLES:
            self.train_msg.setText(self.t["need_more"])
            return
        from ..learner import StudentModel
        self.train_msg.setText(self.t["training"]); self.train_bar.show(); self.train_bar.setValue(0)
        QApplication.processEvents()
        data = {k: self.examples[k] for k in moves + [NOTHING]}

        def progress(f):
            self.train_bar.setValue(int(f * 100)); QApplication.processEvents()
        self.model = StudentModel.train(None, data, progress=progress)
        self.train_bar.hide()
        self.quiz_result, self.blocked = {}, set()
        self.stability.rules = {}
        self.needs_test = True
        self.train_msg.setText(self.t["trained"].format(n=len(moves)))
        self.retext()
        try:
            APP_DIR.mkdir(parents=True, exist_ok=True)
            self.model.save(APP_DIR / "last_model.npz")
            self.load_btn.setVisible(True)
        except Exception:
            pass

    def load_previous(self):
        """The model of the last lesson. It still has to pass the test before it flies."""
        from ..learner import StudentModel
        try:
            self.model = StudentModel.load(None, APP_DIR / "last_model.npz", n_in=N_KEYPOINTS)
        except Exception:
            self.train_msg.setText(self.t["load_failed"]); return
        self.quiz_result, self.blocked, self.stability.rules = {}, set(), {}
        self.needs_test = True
        moves = [k for k in self.model.labels if k != NOTHING]
        self.train_msg.setText(self.t["loaded"].format(n=len(moves)))
        self.retext()

    # ------------------------------------------------------------ step 2: test + quiz

    def start_quiz(self):
        if self.model is None:
            self.quiz_msg.setText(self.t["need_training"]); return
        self.quiz = {"order": list(self.model.labels), "i": 0, "phase": "ready",
                     "t0": time.time(), "got": {k: [] for k in self.model.labels}}
        self.quiz_btn.setEnabled(False)

    def quiz_tick(self, label, conf, hand):
        q = self.quiz
        key = q["order"][q["i"]]
        el = time.time() - q["t0"]
        if q["phase"] == "ready":
            self.cam.overlay = self.t["quiz_ready"].format(g=self.t[key]) + f"  {max(0, 2 - el):.0f}"
            self.cam.overlay_color = QColor(C["warn"])
            if el > 2:
                q["phase"], q["t0"] = "show", time.time()
        else:
            self.cam.overlay = self.t["quiz_show"].format(g=self.t[key]) + f"  {max(0, 3 - el):.0f}"
            self.cam.overlay_color = QColor(C["ok"])
            q["got"][key].append((label, conf, hand))
            if el > 3:
                q["i"] += 1
                q["phase"], q["t0"] = "ready", time.time()
                if q["i"] >= len(q["order"]):
                    self.finish_quiz()

    def finish_quiz(self):
        """Readiness check, judged the way the drone decides (see readiness.py).
        T.S: the old per-frame recall/precision version blocked almost every
        movement in the evaluation, preflight.py still has it for the CLI."""
        from ..readiness import check
        got = self.quiz["got"]
        self.quiz = None
        self.quiz_btn.setEnabled(True)
        st = self.stability
        result, self.blocked = check(got, st.threshold, st.stable_frames,
                                     use_gate=bool(self.gate and self.use_gate), none_label=NOTHING)
        self.quiz_result = {k: (s, self.t[top] if top else "") for k, (s, top) in result.items()}
        nothing_ok = result.get(NOTHING, ("ok", ""))[0] == "ok"
        self.stability.rules = {k: LabelRule(st.threshold, st.stable_frames, blocked=True) for k in self.blocked}
        self.needs_test = False
        if not nothing_ok:
            self.quiz_msg.setText(self.t["quiz_done_none"])
        elif self.blocked:
            self.quiz_msg.setText(self.t["quiz_done_some"])
        else:
            self.quiz_msg.setText(self.t["quiz_done_ok"])
        self.retext()

    # ------------------------------------------------------------ step 3: fly

    def set_mode(self, mode):
        if self.model is None:
            self.fly_status.setText(self.t["need_training"]); return
        if self.needs_test:
            # the paper says moves are tested before they fly; the app has to say the same
            self.fly_status.setText(self.t["need_test"]); return
        if mode == "real" and self.use_gate and self.gate is None:
            self.fly_status.setText(self.t["gate_missing"]); return
        if mode == "virtual" and self.use_gate and self.gate is None:
            self.fly_status.setText(self.t["gate_missing_virtual"])
        self.mode = mode
        self.connect_box.setVisible(mode == "real")
        self.safety.pose.__init__()
        self.stability.reset()
        if self.logger is None:
            try:
                APP_DIR.mkdir(parents=True, exist_ok=True)
                self.logger = CsvLogger(APP_DIR / "logs" / time.strftime("flight_%Y%m%d_%H%M%S.csv"))
            except Exception:
                self.logger = None
        self.vdrone.update()

    def connect_drone(self):
        self.connect_btn.setEnabled(False)
        self.fly_status.setText(self.t["connecting"])
        self.link.connect_tello()

    def on_drone(self, kind, data):
        if kind == "connected":
            self.battery = data.get("battery")
            self.fly_status.setText(self.t["connected"].format(b=data.get("battery", "?")))
        elif kind == "no_drone":
            self.fly_status.setText(self.t["no_drone"]); self.connect_btn.setEnabled(True)
        elif kind == "done":
            if data.get("battery") is not None:
                self.battery = data["battery"]
            if self.pending is not None:
                # the estimated position moves only when the drone confirms the move
                self.safety.apply(self.pending["cmd"])
                self.log_command(self.pending, "ok", done=True)
                self.pending = None
            if data.get("height"):
                self.safety.pose.z = float(data["height"])
            self.vdrone.update()
        elif kind == "drone_error":
            if self.pending is not None:
                self.log_command(self.pending, "failed", done=True)
                self.pending = None
            self.fly_status.setText(data["error"])

    def log_command(self, ev, outcome, done=False):
        """One row per state of a command: blocked (safety reason), sent, ok (confirmed), failed."""
        if not self.logger:
            return
        p = self.safety.pose
        self.logger.log({"time": time.time(), "label": ev["label"], "confidence": ev["confidence"],
                         "command": ev["command"], "safety": outcome, "onset_time": ev["onset_time"],
                         "sent_time": ev["time"], "done_time": time.time() if done else None,
                         "battery": self.battery, "est_x": p.x, "est_y": p.y, "est_z": p.z,
                         "drone": self.mode, "lab_phase": self.lab_now[0],
                         "expected": self.lab_now[1]}, is_event=True)

    def start_lab(self):
        """Lab session for the technical evaluation (teacher settings)."""
        from .lab import LabSession
        if self.mode is None:
            self.fly_status.setText(self.t["lab_need_mode"]); return
        moves = [k for k in self.model.labels if k != NOTHING and k not in self.blocked]
        self.lab = LabSession(moves, rounds=3, seed=int(time.time()), nothing=NOTHING)
        self.go(2)

    def lab_tick(self):
        cur = self.lab.current(time.time())
        if cur is None:
            self.lab, self.lab_now = None, (None, None)
            self.fly_status.setText(self.t["lab_done"])
            return
        phase, exp, left = cur
        self.lab_now = (phase, exp)
        text = {"get_ready": self.t["lab_ready"], "show": self.t["lab_show"],
                "relaxed": self.t["lab_relaxed"], "away": self.t["lab_away"]}[phase]
        self.cam.overlay = text.format(g=self.t.get(exp, exp)) + f"  {left:.0f}"
        self.cam.overlay_color = QColor(C["ok"] if phase == "show" else C["warn"])

    def fly_tick(self, label, conf, hand):
        d = self.stability.update(label, conf, time.time(), hand_present=hand)
        if self.logger:
            self.logger.log({"time": time.time(), "frame": 1, "label": label, "confidence": conf,
                             "hand": hand, "run_length": d.run_length, "filter_reason": d.reason,
                             "battery": self.battery, "drone": self.mode,
                             "lab_phase": self.lab_now[0], "expected": self.lab_now[1]})
        if d.reason == "no_hand" and label != NOTHING:
            self.fly_status.setText(self.t["no_hand"])
        if d.fire and d.fire in ACTIONS:
            act, amount = ACTIONS[d.fire]
            self.send(Command(act, amount), d.fire, conf=conf, onset=d.onset_time)

    def send(self, cmd: Command, source, conf=None, onset=None):
        if self.mode is None:
            self.fly_status.setText(self.t["need_training"]); return
        if self.mode == "real" and (self.link.drone is None or self.link.busy):
            self.fly_status.setText(self.t["wait"] if self.link.busy else self.t["connect_steps"].split("\n")[1])
            return
        battery = self.battery if self.mode == "real" else None
        verdict = self.safety.check(cmd, battery)
        name = self.t.get(source, cmd.action.value) if source != "key" else cmd.action.value
        ev = {"time": time.time(), "label": source, "confidence": conf, "command": str(cmd),
              "onset_time": onset, "cmd": cmd}
        if not verdict.allowed:
            self.log_command(ev, verdict.reason)
            msg = self.t.get(SAFETY_REASON.get(verdict.reason, ""), verdict.reason)
            self.vdrone.flash = msg; self.fly_status.setText(msg); self.vdrone.update()
            return
        self.vdrone.flash = ""
        if self.mode == "real":
            # allowed and sent; "ok" is logged only when the drone confirms (on_drone)
            self.log_command(ev, "sent")
            self.pending = ev
            if not self.link.send(cmd):
                self.log_command(ev, "failed", done=True); self.pending = None
                return
        else:
            self.safety.apply(cmd)
            self.log_command(ev, "ok", done=True)
        self.fly_status.setText(self.t["last_cmd"].format(c=f"{ICON.get(source, '')} {name}"))
        self.vdrone.animate()

    def emergency(self):
        self.link.emergency()
        self.safety.pose.airborne = False
        self.safety.pose.z = 0
        self.fly_status.setText(self.t["stopped"])
        self.vdrone.animate()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Escape, Qt.Key_Space):
            self.emergency()
        else:
            super().keyPressEvent(e)

    def show_report(self):
        if self.logger is None:
            return
        try:
            from ..report import build_report
            self.logger._f.flush()
            out = build_report(self.logger.path)
            webbrowser.open(out.as_uri())
        except Exception as e:
            self.fly_status.setText(str(e))

    # ------------------------------------------------------------ navigation / teacher

    def go(self, i):
        if self.recording:
            self.stop_recording()
        self.pages.setCurrentIndex(i)
        self.step_btns[i].setChecked(True)

    def teacher_settings(self):
        d = QDialog(self); d.setWindowTitle(self.t["teacher"])
        f = QFormLayout(d)
        th = QDoubleSpinBox(); th.setRange(0.5, 0.99); th.setSingleStep(0.05); th.setValue(self.stability.threshold)
        fr = QSpinBox(); fr.setRange(1, 15); fr.setValue(self.stability.stable_frames)
        box = QSpinBox(); box.setRange(50, 500); box.setValue(int(self.safety.half_width_cm)); box.setSuffix(" cm")
        ceil = QSpinBox(); ceil.setRange(50, 300); ceil.setValue(int(self.safety.max_height_cm)); ceil.setSuffix(" cm")
        f.addRow("Confidence threshold", th); f.addRow("Stable frames", fr)
        f.addRow("Flying area (half width)", box); f.addRow("Ceiling", ceil)
        ok = QPushButton("OK"); ok.clicked.connect(d.accept); f.addRow(ok)
        lab = QPushButton(self.t["lab_button"]); f.addRow(lab)
        lab_wanted = []
        lab.clicked.connect(lambda: (lab_wanted.append(1), d.reject()))
        before = (self.stability.threshold, self.stability.stable_frames, self.use_gate)
        if not d.exec() and lab_wanted:
            self.start_lab()
            return
        if True:
            self.stability.threshold = th.value(); self.stability.stable_frames = fr.value()
            self.safety.half_width_cm = box.value(); self.safety.max_height_cm = ceil.value()
            # T.S: any change to the decision rule means the old test no longer holds
            if (self.stability.threshold, self.stability.stable_frames, self.use_gate) != before:
                self.needs_test = True if self.model is not None else self.needs_test
                self.blocked, self.quiz_result, self.stability.rules = set(), {}, {}
            self.vdrone.update()

    def closeEvent(self, e):
        if self.mode == "real" and self.safety.pose.airborne:
            self.link.send(Command(Action.LAND))
            time.sleep(0.5)
        self.camera.close()
        if self.logger:
            self.logger.close()
        super().closeEvent(e)


def selftest(out_path):
    """Used by the build script: does the packed exe find its models? No window, no camera."""
    import json
    res = {}
    try:
        from ..backbone import asset_path
        from ..handgate import MediaPipeHandGate
        g = MediaPipeHandGate(asset_path("hand_landmarker.task"))
        vec, _ = g.keypoints(np.zeros((480, 640, 3), np.uint8))
        res["hand_detector"] = "loaded, no hand in a black picture" if vec is None else "ERROR hand in a black picture"
        g.close()
    except Exception as e:
        res["hand_gate"] = f"ERROR {e!r}"
    try:
        import djitellopy  # noqa: F401
        import cv2  # noqa: F401
        res["drone_and_camera_libs"] = True
    except Exception as e:
        res["drone_and_camera_libs"] = f"ERROR {e!r}"
    Path(out_path).write_text(json.dumps(res, indent=1))
    return 0 if not any(str(v).startswith("ERROR") for v in res.values()) else 1


def main():
    if "--selftest" in sys.argv:
        sys.exit(selftest(sys.argv[sys.argv.index("--selftest") + 1]))
    app = QApplication(sys.argv)
    app.setApplicationName("SkyTrAIner")
    w = App()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
