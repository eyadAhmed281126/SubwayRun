import time

# CONSTANTS
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24


class GestureController:

    def __init__(self):
        # ---------------- Visibility / calibration ----------------
        self.min_visibility = 0.5
        self.baseline = None
        self.calibration_frames = 60
        self.calibration_samples = []
        self.is_calibrated = False
        self.is_calibrating = False
        self.calibration_max_std = 0.015
        self.calibration_restarts = 0
        self.min_torso_height = 0.05

        # ---------------- Thresholds (ratios of torso height) ----------------
        self.jump_threshold = -0.12
        self.jump_velocity = -0.8
        self.slide_threshold = 0.15
        self.side_threshold = 0.15
        self.side_reset = 0.07
        self.lane_armed = True

        self.jump_cooldown = 0.6
        self.last_jump_time = 0.0

        # ---------------- Smoothing ----------------
        self.smooth_alpha = 0.5
        self._smooth = None
        self._prev = None

    # ------------------------------------------------------------------
    # Landmarks helpers
    # ------------------------------------------------------------------
    def is_landmark_visible(self, landmark):
        return landmark["visibility"] >= self.min_visibility

    def _center(self, landmarks, left_idx, right_idx):
        if landmarks is None:
            return None

        left = landmarks[left_idx]
        right = landmarks[right_idx]

        if not self.is_landmark_visible(left) or not self.is_landmark_visible(right):
            return None

        return ((left["x"] + right["x"]) / 2, (left["y"] + right["y"]) / 2)

    def get_shoulder_center(self, landmarks):
        return self._center(landmarks, LEFT_SHOULDER, RIGHT_SHOULDER)

    def get_hip_center(self, landmarks):
        return self._center(landmarks, LEFT_HIP, RIGHT_HIP)

    def extract_features(self, landmarks, require_hip=True):
        if landmarks is None:
            return None

        shoulder_center = self.get_shoulder_center(landmarks)
        if shoulder_center is None:
            return None

        hip_center = self.get_hip_center(landmarks)
        if require_hip and hip_center is None:
            return None

        features = {"shoulder_center": shoulder_center}

        if hip_center is not None:
            features["hip_center"] = hip_center
            features["torso_height"] = hip_center[1] - shoulder_center[1]

        return features

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------
    def start_calibration(self):
        self.baseline = None
        self.calibration_samples = []
        self.calibration_restarts = 0
        self.is_calibrated = False
        self.is_calibrating = True
        self._smooth = None
        self._prev = None
        self.lane_armed = True

    @staticmethod
    def _std(values):
        mean = sum(values) / len(values)
        return (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5

    def _is_stable(self, samples):
        xs = [s["shoulder_center"][0] for s in samples]
        ys = [s["shoulder_center"][1] for s in samples]
        return (
            self._std(xs) < self.calibration_max_std
            and self._std(ys) < self.calibration_max_std
        )

    def _calculate_baseline(self):
        samples = self.calibration_samples
        count = len(samples)
        baseline = {}

        for key in samples[0]:
            if isinstance(samples[0][key], tuple):
                baseline[key] = (
                    sum(s[key][0] for s in samples) / count,
                    sum(s[key][1] for s in samples) / count,
                )
            else:
                baseline[key] = sum(s[key] for s in samples) / count

        return baseline

    def calibrate(self, landmarks):
        if not self.is_calibrating:
            return False

        features = self.extract_features(landmarks, require_hip=True)

        if features is None:
            return False

        if features["torso_height"] < self.min_torso_height:
            return False

        self.calibration_samples.append(features)

        if len(self.calibration_samples) >= self.calibration_frames:
            if not self._is_stable(self.calibration_samples):
                self.calibration_samples = []
                self.calibration_restarts += 1
                return False

            self.baseline = self._calculate_baseline()
            self.is_calibrating = False
            self.is_calibrated = True
            return True

        return False

    def reset_calibration(self):
        self.baseline = None
        self.calibration_samples = []
        self.calibration_restarts = 0
        self.is_calibrated = False
        self.is_calibrating = False
        self._smooth = None
        self._prev = None
        self.lane_armed = True

    def get_calibration_progress(self):
        return len(self.calibration_samples), self.calibration_frames

    # ------------------------------------------------------------------
    # Movement
    # ------------------------------------------------------------------
    def get_movement(self, landmarks):
        if not self.is_calibrated:
            return None

        features = self.extract_features(landmarks, require_hip=False)

        if features is None:
            return None

        th = self.baseline["torso_height"]
        movement = {
            "shoulder_y": (features["shoulder_center"][1] - self.baseline["shoulder_center"][1]) / th,
            "shoulder_x": (features["shoulder_center"][0] - self.baseline["shoulder_center"][0]) / th,
            "hip_y": None,
            "hip_x": None,
        }

        if "hip_center" in features:
            movement["hip_y"] = (features["hip_center"][1] - self.baseline["hip_center"][1]) / th
            movement["hip_x"] = (features["hip_center"][0] - self.baseline["hip_center"][0]) / th

        return movement

    # ------------------------------------------------------------------
    # Final action
    # ------------------------------------------------------------------
    def get_action(self, landmarks):
        movement = self.get_movement(landmarks)
        if movement is None:
            return "NONE"

        now = time.monotonic()

        # 1) smoothing
        sx, sy = movement["shoulder_x"], movement["shoulder_y"]
        if self._smooth is None:
            self._smooth = (sx, sy)
        else:
            a = self.smooth_alpha
            self._smooth = (a * sx + (1 - a) * self._smooth[0],
                            a * sy + (1 - a) * self._smooth[1])
        x, y = self._smooth

        # 2) vertical velocity
        vy = 0.0
        if self._prev is not None:
            dt = now - self._prev[1]
            if dt > 0:
                vy = (y - self._prev[0]) / dt
        self._prev = (y, now)

        # 3) JUMP (by distance or speed), highest priority
        if y < self.jump_threshold or vy < self.jump_velocity:
            if now - self.last_jump_time >= self.jump_cooldown:
                self.last_jump_time = now
                return "JUMP"
            return "NONE"

        # 4) LEFT / RIGHT with hysteresis (one action per lean)
        if abs(x) < self.side_reset:
            self.lane_armed = True
        if self.lane_armed:
            if x < -self.side_threshold:
                self.lane_armed = False
                return "LEFT"      # swap with RIGHT if the image is mirrored
            if x > self.side_threshold:
                self.lane_armed = False
                return "RIGHT"

        # 5) SLIDE only when there's no sideways lean
        if y > self.slide_threshold and abs(x) < self.side_threshold:
            return "SLIDE"

        return "NONE"