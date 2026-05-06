import cv2
import numpy as np


def _log(msg):
    """Minimal logger so we can trace which pipeline succeeded."""
    pass  # flip to print() for debugging: print(f"[QR] {msg}")


class QRScanner:
    def __init__(self):
        self._detector = cv2.QRCodeDetector()
        self._last_data = None
        self._last_data_count = 0
        self._confirm_threshold = 1
        self._frame_index = 0

        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        self._pyzbar_decode = None
        try:
            from pyzbar.pyzbar import decode as _decode
            self._pyzbar_decode = _decode
            _log("pyzbar loaded")
        except Exception:
            _log("pyzbar not available")

    # ------------------------------------------------------------------
    # Detection helpers — each wrapped for safety
    # ------------------------------------------------------------------

    def _safe_opencv(self, img):
        try:
            data, points, _ = self._detector.detectAndDecode(img)
            if points is not None and data and data.strip():
                return data, points
        except cv2.error:
            pass
        return None, None

    def _safe_pyzbar(self, img):
        if self._pyzbar_decode is None:
            return None, None
        try:
            gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            results = self._pyzbar_decode(gray)
            if results:
                r = results[0]
                pts = r.polygon
                if len(pts) == 4:
                    return r.data.decode("utf-8"), np.array([(p.x, p.y) for p in pts], dtype=np.float32)
        except Exception:
            pass
        return None, None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_and_decode(self, frame):
        self._frame_index += 1

        # ——— Fast path: original colour frame (works well for clean codes) ———
        data, points = self._safe_opencv(frame)
        if data:
            _log(f"F{self._frame_index}: opencv-original")
            return self._emit(frame, data, points, True)

        # ——— Convert to gray once, reuse ———
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ——— OpenCV on plain gray ———
        gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        data, points = self._safe_opencv(gray_bgr)
        if data:
            _log(f"F{self._frame_index}: opencv-gray")
            return self._emit(frame, data, points, True)

        # ——— pyzbar on original gray ———
        data, points = self._safe_pyzbar(gray)
        if data:
            _log(f"F{self._frame_index}: pyzbar")
            return self._emit(frame, data, points, True)

        # ——— CLAHE (handles uneven lighting) ———
        clahe = self._clahe.apply(gray)
        clahe_bgr = cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR)
        data, points = self._safe_opencv(clahe_bgr)
        if data:
            _log(f"F{self._frame_index}: opencv-clahe")
            return self._emit(frame, data, points, False)

        # ——— Every 4th frame, try pyzbar on CLAHE ———
        if self._frame_index % 4 == 0:
            data, points = self._safe_pyzbar(clahe)
            if data:
                _log(f"F{self._frame_index}: pyzbar-clahe")
                return self._emit(frame, data, points, True)

        # Reset confirmation on miss
        self._last_data = None
        self._last_data_count = 0
        return frame, None

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _emit(self, frame, data, points, confirmed):
        if confirmed:
            data = self._debounce(data)
        else:
            self._last_data = None
            self._last_data_count = 0

        if data and points is not None:
            self._draw_overlay(frame, points, data)
            return frame, data

        return frame, None

    def _debounce(self, data):
        if data == self._last_data:
            self._last_data_count += 1
        else:
            self._last_data = data
            self._last_data_count = 1
        if self._last_data_count >= self._confirm_threshold:
            return self._last_data
        return None

    def _draw_overlay(self, frame, points, data):
        try:
            pts = points.astype(int)
            for i in range(4):
                cv2.line(frame, tuple(pts[i]), tuple(pts[(i + 1) % 4]), (0, 255, 0), 2)
            x, y = pts[0]
            cv2.putText(frame, data, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        except Exception:
            pass
