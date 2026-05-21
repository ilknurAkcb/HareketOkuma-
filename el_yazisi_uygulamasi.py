
import cv2
import numpy as np
import time
import math
import os
import urllib.request
import pickle
from collections import deque

# ──────────────────────────────────────────────
# Google OAuth Login
# ──────────────────────────────────────────────
SCOPES = [
    "https://www.googleapis.com/auth/userinfo.profile",
    "https://www.googleapis.com/auth/userinfo.email",
    "openid",
]
TOKEN_FILE = "token.pickle"
CREDENTIALS_FILE = "credentials.json"

try:
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from google.auth.transport.requests import Request
    import requests as _requests
    GOOGLE_AUTH_AVAILABLE = True
except ImportError:
    GOOGLE_AUTH_AVAILABLE = False


def google_login():
    """Google OAuth akışını çalıştırır, kullanıcı bilgilerini döndürür."""
    if not GOOGLE_AUTH_AVAILABLE:
        print("\n[HATA] Google auth kütüphaneleri eksik. Yüklemek için:")
        print("  pip install google-auth google-auth-oauthlib requests\n")
        return None

    if not os.path.exists(CREDENTIALS_FILE):
        print(f"\n[HATA] '{CREDENTIALS_FILE}' dosyası bulunamadı.")
        print("Google Cloud Console'dan credentials.json indirip bu klasöre koyun.")
        print("Adımlar: console.cloud.google.com -> APIs & Services -> Credentials\n")
        return None

    creds = None
    if os.path.exists(TOKEN_FILE):
        with open(TOKEN_FILE, "rb") as f:
            creds = pickle.load(f)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(CREDENTIALS_FILE, SCOPES)
            creds = flow.run_local_server(port=0)
        with open(TOKEN_FILE, "wb") as f:
            pickle.dump(creds, f)

    # Kullanıcı bilgilerini al
    resp = _requests.get(
        "https://www.googleapis.com/oauth2/v2/userinfo",
        headers={"Authorization": f"Bearer {creds.token}"},
    )
    if resp.status_code == 200:
        return resp.json()  # name, email, picture vb.
    return None


# ──────────────────────────────────────────────
# MediaPipe Tasks API Kurulumu
# ──────────────────────────────────────────────
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# El modeli dosyasını indir (ilk çalıştırmada otomatik)
MODEL_PATH = "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"

if not os.path.exists(MODEL_PATH):
    print("El takip modeli indiriliyor (ilk seferde gerekli)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Model indirildi!\n")

# ──────────────────────────────────────────────
# Ayarlar
# ──────────────────────────────────────────────
CANVAS_WIDTH = 1280
CANVAS_HEIGHT = 720

# Renk paleti (BGR)
COLORS = {
    "Beyaz": (255, 255, 255),
    "Kirmizi": (0, 0, 255),
    "Yesil": (0, 255, 0),
    "Mavi": (255, 0, 0),
    "Sari": (0, 255, 255),
    "Mor": (255, 0, 255),
}
COLOR_NAMES = list(COLORS.keys())
COLOR_VALUES = list(COLORS.values())

# Parmak landmark indeksleri
INDEX_TIP = 8
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_TIP = 20
THUMB_TIP = 4

INDEX_PIP = 6
MIDDLE_PIP = 10
RING_PIP = 14
PINKY_PIP = 18
THUMB_IP = 3

# El iskeleti bağlantıları
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


class HandWritingApp:
    def __init__(self, user_info=None):
        self.user_info = user_info  # Google'dan gelen kullanıcı verisi
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CANVAS_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CANVAS_HEIGHT)

        self.canvas = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 3), dtype=np.uint8)
        self.history = deque(maxlen=50)

        self.current_color_idx = 0
        self.brush_thickness = 4
        self.prev_point = None
        self.mode = "BEKLEME"

        self.smooth_points = deque(maxlen=5)

        self.fps_time = time.time()
        self.fps = 0

        # Async callback sonucu
        self.latest_result = None

    def _result_callback(self, result, output_image, timestamp_ms):
        """HandLandmarker async sonuç callback'i."""
        self.latest_result = result

    def count_fingers_up(self, landmarks, handedness_str):
        """Hangi parmaklar yukarıda?"""
        lm = landmarks
        fingers = []

        is_right = handedness_str == "Right"
        if is_right:
            fingers.append(lm[THUMB_TIP].x < lm[THUMB_IP].x)
        else:
            fingers.append(lm[THUMB_TIP].x > lm[THUMB_IP].x)

        fingers.append(lm[INDEX_TIP].y < lm[INDEX_PIP].y)
        fingers.append(lm[MIDDLE_TIP].y < lm[MIDDLE_PIP].y)
        fingers.append(lm[RING_TIP].y < lm[RING_PIP].y)
        fingers.append(lm[PINKY_TIP].y < lm[PINKY_PIP].y)

        return fingers

    def get_finger_pos(self, landmarks, tip_id, w, h):
        lm = landmarks[tip_id]
        return int(lm.x * w), int(lm.y * h)

    def smooth_position(self, point):
        self.smooth_points.append(point)
        return (
            int(np.mean([p[0] for p in self.smooth_points])),
            int(np.mean([p[1] for p in self.smooth_points])),
        )

    def save_to_history(self):
        self.history.append(self.canvas.copy())

    def undo(self):
        if self.history:
            self.canvas = self.history.pop()
        else:
            self.canvas = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 3), dtype=np.uint8)

    def clear_canvas(self):
        self.save_to_history()
        self.canvas = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 3), dtype=np.uint8)

    def draw_hand_skeleton(self, frame, landmarks, w, h):
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
        for s, e in HAND_CONNECTIONS:
            if s < len(pts) and e < len(pts):
                cv2.line(frame, pts[s], pts[e], (80, 80, 80), 1, cv2.LINE_AA)
        for pt in pts:
            cv2.circle(frame, pt, 3, (100, 100, 100), -1)

    def draw_ui(self, frame):
        h, w, _ = frame.shape

        # Üst bar
        ov = frame.copy()
        cv2.rectangle(ov, (0, 0), (w, 70), (30, 30, 30), -1)
        cv2.addWeighted(ov, 0.7, frame, 0.3, 0, frame)

        mode_colors = {"BEKLEME": (128, 128, 128), "CIZIM": (0, 200, 0),
                       "IMLEC": (200, 150, 0), "TEMIZLE": (0, 0, 200)}
        mode_labels = {"BEKLEME": "BEKLEME", "CIZIM": "CIZIM MODU",
                       "IMLEC": "IMLEC MODU", "TEMIZLE": "TEMIZLENIYOR..."}
        c = mode_colors.get(self.mode, (128, 128, 128))
        t = mode_labels.get(self.mode, self.mode)
        cv2.circle(frame, (25, 35), 12, c, -1)
        cv2.putText(frame, t, (45, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Renk paleti
        px = 300
        for i, (name, clr) in enumerate(COLORS.items()):
            x = px + i * 45
            th = 3 if i == self.current_color_idx else 1
            bc = (255, 255, 255) if i == self.current_color_idx else (100, 100, 100)
            cv2.rectangle(frame, (x, 10), (x + 35, 50), clr, -1)
            cv2.rectangle(frame, (x, 10), (x + 35, 50), bc, th)

        tx = px + len(COLORS) * 45 + 20
        cv2.putText(frame, f"Kalem: {self.brush_thickness}px", (tx, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, f"FPS: {self.fps}", (w - 120, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        # Kullanıcı adını sağ üst köşede göster
        if self.user_info:
            name = self.user_info.get("name", "")
            email = self.user_info.get("email", "")
            label = f"{name} ({email})"
            (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.putText(frame, label, (w - tw - 10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 220, 100), 1)

        # Alt bar
        ov2 = frame.copy()
        cv2.rectangle(ov2, (0, h - 40), (w, h), (30, 30, 30), -1)
        cv2.addWeighted(ov2, 0.7, frame, 0.3, 0, frame)
        cv2.putText(frame,
                    "[1-6] Renk  [+/-] Kalinlik  [C] Temizle  [S] Kaydet  [U] Geri Al  [Q] Cikis",
                    (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    def draw_cursor(self, frame, pos, mode):
        if mode == "CIZIM":
            clr = COLOR_VALUES[self.current_color_idx]
            cv2.circle(frame, pos, self.brush_thickness + 4, clr, 2)
            cv2.circle(frame, pos, 3, clr, -1)
        elif mode == "IMLEC":
            cv2.circle(frame, pos, 12, (200, 150, 0), 2)
            cv2.line(frame, (pos[0] - 15, pos[1]), (pos[0] + 15, pos[1]), (200, 150, 0), 1)
            cv2.line(frame, (pos[0], pos[1] - 15), (pos[0], pos[1] + 15), (200, 150, 0), 1)

    def run(self):
        print("\n" + "=" * 50)
        print("  El Hareketi ile Yazi Yazma Uygulamasi")
        print("=" * 50)
        print("\nKontroller:")
        print("  Isaret parmagi        -> Cizim modu")
        print("  Isaret + orta parmak  -> Imlec modu (cizim duraklar)")
        print("  Avuc acik             -> Ekrani temizle")
        print("  'S' -> Kaydet  |  'C' -> Temizle  |  'Q' -> Cikis")
        print("\nKamera baslatiliyor...\n")

        # HandLandmarker (LIVE_STREAM)
        base_opts = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=base_opts,
            running_mode=vision.RunningMode.LIVE_STREAM,
            num_hands=1,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
            result_callback=self._result_callback,
        )
        landmarker = vision.HandLandmarker.create_from_options(options)

        ts = 0
        drawing_started = False
        clear_counter = 0

        try:
            while self.cap.isOpened():
                ret, frame = self.cap.read()
                if not ret:
                    print("Kamera okunamadi!")
                    break

                frame = cv2.flip(frame, 1)
                frame = cv2.resize(frame, (CANVAS_WIDTH, CANVAS_HEIGHT))
                h, w, _ = frame.shape

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts += 33
                landmarker.detect_async(mp_img, ts)

                current_mode = "BEKLEME"
                result = self.latest_result

                if result and result.hand_landmarks:
                    for idx, landmarks in enumerate(result.hand_landmarks):
                        self.draw_hand_skeleton(frame, landmarks, w, h)

                        hand_label = "Right"
                        if result.handedness and idx < len(result.handedness):
                            hand_label = result.handedness[idx][0].category_name

                        fingers = self.count_fingers_up(landmarks, hand_label)
                        up_count = sum(fingers)

                        ipos = self.get_finger_pos(landmarks, INDEX_TIP, w, h)
                        spos = self.smooth_position(ipos)

                        if up_count >= 4:
                            current_mode = "TEMIZLE"
                            clear_counter += 1
                            if clear_counter > 15:
                                self.clear_canvas()
                                clear_counter = 0
                            self.prev_point = None
                            drawing_started = False

                        elif fingers[1] and not fingers[2] and not fingers[3] and not fingers[4]:
                            current_mode = "CIZIM"
                            clear_counter = 0
                            if not drawing_started:
                                self.save_to_history()
                                drawing_started = True

                            if self.prev_point is not None:
                                d = math.hypot(spos[0] - self.prev_point[0],
                                               spos[1] - self.prev_point[1])
                                if d < 80:
                                    cv2.line(self.canvas, self.prev_point, spos,
                                             COLOR_VALUES[self.current_color_idx],
                                             self.brush_thickness, cv2.LINE_AA)
                            self.prev_point = spos
                            self.draw_cursor(frame, spos, "CIZIM")

                        elif fingers[1] and fingers[2] and not fingers[3] and not fingers[4]:
                            current_mode = "IMLEC"
                            clear_counter = 0
                            self.prev_point = None
                            drawing_started = False
                            self.draw_cursor(frame, spos, "IMLEC")

                        else:
                            current_mode = "BEKLEME"
                            clear_counter = 0
                            self.prev_point = None
                            drawing_started = False
                else:
                    self.prev_point = None
                    drawing_started = False
                    clear_counter = 0
                    self.smooth_points.clear()

                self.mode = current_mode

                # Canvas'ı kamera ile birleştir
                gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
                _, mask = cv2.threshold(gray, 5, 255, cv2.THRESH_BINARY)
                mask_inv = cv2.bitwise_not(mask)
                combined = cv2.add(
                    cv2.bitwise_and(frame, frame, mask=mask_inv),
                    cv2.bitwise_and(self.canvas, self.canvas, mask=mask),
                )

                self.draw_ui(combined)

                now = time.time()
                self.fps = int(1 / max(now - self.fps_time, 0.001))
                self.fps_time = now

                cv2.imshow("El Hareketi ile Yazi Yazma", combined)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break
                elif key == ord("c"):
                    self.clear_canvas()
                elif key == ord("s"):
                    fn = f"cizim_{int(time.time())}.png"
                    cv2.imwrite(fn, self.canvas)
                    print(f"Cizim kaydedildi: {fn}")
                elif key == ord("u"):
                    self.undo()
                elif key in (ord("+"), ord("=")):
                    self.brush_thickness = min(self.brush_thickness + 1, 30)
                elif key == ord("-"):
                    self.brush_thickness = max(self.brush_thickness - 1, 1)
                elif key in [ord(str(i)) for i in range(1, 7)]:
                    self.current_color_idx = int(chr(key)) - 1

        finally:
            landmarker.close()
            self.cap.release()
            cv2.destroyAllWindows()
            print("\nUygulama kapatildi.")


if __name__ == "__main__":
    app = HandWritingApp()
    app.run()