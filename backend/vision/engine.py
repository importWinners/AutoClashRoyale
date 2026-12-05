"""OpenCV card recognition, elixir measurement, tower collapse & enemy threat vision engine."""
from collections import deque
from contextlib import suppress
from math import isfinite
from pathlib import Path
from statistics import median
from time import time

from backend.models import EnemyThreat, GameState, HandCard
from backend.voice.parser import CARDS, GRID_COLS, GRID_ROWS


TEMPLATE_SIZE = (48, 48)
CARD_MARGIN = 0.04
DEFAULT_HSV = [[125, 90, 90], [179, 255, 255]]
ELIXIR_SEGMENTS = 10
MAX_TEMPLATE_BYTES = 2 * 1024 * 1024


class VisionEngine:
    """Recognize hand cards and estimate elixir from calibrated BGR frames."""

    def __init__(self, calibration: dict, template_root: Path):
        import cv2
        import numpy as np

        self.cv = cv2
        self.np = np
        self.config = calibration if isinstance(calibration, dict) else {}
        self.template_root = Path(template_root)
        self.elixir_history: deque[int] = deque(maxlen=3)
        self._tower_seen_intact = [False, False]
        self._tower_gone_streak = [0, 0]
        self._tower_destroyed = [False, False]
        self._tower_confirmed_collapse = [False, False]
        self._tower_recover_streak = [0, 0]
        self.templates = []
        self.reload_templates()

    def _resize_card(self, image):
        height, width = image.shape[:2]
        interpolation = self.cv.INTER_AREA if min(height, width) >= 48 else self.cv.INTER_LINEAR
        return self.cv.resize(image, TEMPLATE_SIZE, interpolation=interpolation)

    def _card_feature(self, image):
        np = self.np
        pixels = self._resize_card(image).reshape(-1, 3).astype(np.float32)
        texture = pixels - pixels.mean(axis=0)
        if np.mean(texture * texture) < 4:
            return None
        vector = texture.ravel()
        return vector / np.linalg.norm(vector)

    def _card_gray_feature(self, image):
        np = self.np
        resized = self._resize_card(image)
        gray = self.cv.cvtColor(resized, self.cv.COLOR_BGR2GRAY) if resized.ndim == 3 else resized
        pixels = gray.reshape(-1).astype(np.float32)
        texture = pixels - pixels.mean()
        if np.mean(texture * texture) < 4:
            return None
        return texture / np.linalg.norm(texture)

    def reload_templates(self) -> int:
        """Load and pre-normalize BGR and grayscale card template banks into memory."""
        templates = []
        gray_templates = []
        for name in CARDS:
            for path in sorted((self.template_root / name).glob("*.png")):
                if path.is_symlink():
                    continue
                try:
                    raw = path.read_bytes()
                    if len(raw) > MAX_TEMPLATE_BYTES:
                        continue
                    image = self.cv.imdecode(self.np.frombuffer(raw, dtype=self.np.uint8), self.cv.IMREAD_COLOR)
                except (OSError, self.cv.error):
                    continue
                if image is not None:
                    feature = self._card_feature(image)
                    gray_feature = self._card_gray_feature(image)
                    if feature is not None and gray_feature is not None:
                        templates.append((name, feature))
                        gray_templates.append(gray_feature)
        # Publish the names and matrix together so a running analysis sees a complete set.
        matrix = self.np.stack([feature for _, feature in templates]) if templates else None
        gray_matrix = self.np.stack(gray_templates) if gray_templates else None
        names = [name for name, _ in templates]
        self._template_bank = (names, matrix)
        self._gray_template_bank = (names, gray_matrix)
        self.templates = list(zip(names, matrix)) if matrix is not None else []
        return len(templates)

    def _valid_frame(self, frame):
        return (isinstance(frame, self.np.ndarray) and frame.dtype == self.np.uint8
                and frame.ndim == 3 and frame.shape[2] == 3 and frame.size > 0)

    @staticmethod
    def _bounds_pixels(bounds, width, height):
        try:
            left, top, right, bottom = bounds
            if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                return None
        except (TypeError, ValueError):
            return None
        x1, y1, x2, y2 = round(left * width), round(top * height), round(right * width), round(bottom * height)
        return (x1, y1, x2, y2) if x1 < x2 and y1 < y2 else None

    @staticmethod
    def crop(frame, bounds):
        height, width = frame.shape[:2]
        box = VisionEngine._bounds_pixels(bounds, width, height)
        if box is None:
            raise ValueError(f"Invalid or empty normalized calibration region: {bounds}")
        x1, y1, x2, y2 = box
        return frame[y1:y2, x1:x2]

    @staticmethod
    def _slot_bounds(config, index):
        slots = config.get("slots")
        return slots[index] if isinstance(slots, (list, tuple)) and index < len(slots) else None

    def template_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for name, _ in self.templates:
            counts[name] = counts.get(name, 0) + 1
        return counts

    def _resolved_card_dir(self, card_name: str) -> Path:
        if card_name not in CARDS:
            raise ValueError(f"Unknown card: {card_name}")
        root = self.template_root.resolve()
        card_dir = (root / card_name).resolve()
        if not card_dir.is_relative_to(root):
            raise ValueError(f"Invalid template directory for card: {card_name}")
        return card_dir

    def delete_templates(self, card_name: str) -> int:
        """Delete all saved PNG templates for `card_name` and refresh the template bank."""
        card_dir = self._resolved_card_dir(card_name)
        removed = 0
        if card_dir.exists():
            for path in card_dir.glob("*.png"):
                path.unlink()
                removed += 1
            with suppress(OSError):
                card_dir.rmdir()
        self.reload_templates()
        return removed

    def register_template(self, frame, slot_index: int, card_name: str, filename: str = "template.png") -> Path:
        """Crop a hand slot from a gameplay frame and save it as a card template."""
        card_dir = self._resolved_card_dir(card_name)
        if not 1 <= slot_index <= 4:
            raise ValueError("slot_index must be between 1 and 4.")
        if (
            Path(filename).name != filename
            or any(character in filename for character in "/\\:")
            or Path(filename).suffix != ".png"
        ):
            raise ValueError("Template filename must be a PNG basename.")
        if not self._valid_frame(frame):
            raise ValueError("Expected a nonempty 8-bit BGR frame.")
        roi = self.crop(frame, self._slot_bounds(self.config, slot_index - 1))
        image = self._resize_card(roi)
        if self._card_feature(image) is None:
            raise ValueError("Card crop has insufficient texture.")
        encoded, buffer = self.cv.imencode(".png", image)
        if not encoded:
            raise OSError("Could not encode the card template as PNG.")
        out_path = card_dir / filename
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(buffer.tobytes())
        self.reload_templates()
        return out_path

    def analyze(self, frame, *, match_active: bool = True) -> GameState:
        state, _ = self.analyze_with_debug(frame, match_active=match_active, draw=False)
        return state

    def analyze_with_debug(
        self,
        frame,
        *,
        match_active: bool = True,
        draw: bool = True,
        battle_bounds: list[float] | None = None,
    ):
        state, debug_img = self._analyze(frame, match_active, draw)
        if debug_img is not None and battle_bounds:
            box = self._bounds_pixels(battle_bounds, debug_img.shape[1], debug_img.shape[0])
            if box is not None:
                bcolor = (240, 210, 60) if match_active else (100, 140, 255)
                self._overlay(debug_img, box, "HUD: Battle" if match_active else "HUD: Idle", bcolor)
        return state, debug_img

    def diagnose(self, frame, *, match_active: bool = True):
        """Return state, annotated frame, and per-region measurements."""
        diagnostics = {}
        state, image = self._analyze(frame, match_active, True, diagnostics)
        return state, image, diagnostics

    def _match_card_with_shifts(self, frame, box, bank, threshold, feature_fn=None):
        x1, y1, x2, y2 = box
        height, width = frame.shape[:2]
        ranked, rejection, confidence = self._match_card(frame[y1:y2, x1:x2], bank, threshold, feature_fn=feature_fn)
        if rejection == "below_threshold" or (rejection is None and confidence < 0.88):
            slot_w, slot_h = x2 - x1, y2 - y1
            best_ranked, best_rej, best_conf = ranked, rejection, confidence
            seen = {(0, 0)}
            for y_frac in (0.0, -0.03, 0.03, -0.06, 0.06):
                dy = round(slot_h * y_frac)
                if y1 + dy < 0 or y2 + dy > height:
                    continue
                for x_frac in (0.0, -0.03, 0.03, -0.06, 0.06):
                    dx = round(slot_w * x_frac)
                    if (dx, dy) in seen or x1 + dx < 0 or x2 + dx > width:
                        continue
                    seen.add((dx, dy))
                    alt_ranked, alt_rej, alt_conf = self._match_card(
                        frame[y1 + dy : y2 + dy, x1 + dx : x2 + dx], bank, threshold, feature_fn=feature_fn
                    )
                    if alt_rej is None and (best_rej is not None or alt_conf > best_conf):
                        best_ranked, best_rej, best_conf = alt_ranked, alt_rej, alt_conf
            return best_ranked, best_rej, best_conf
        return ranked, rejection, confidence

    def _match_card(self, crop, bank, threshold, feature_fn=None):
        names, matrix = bank
        if crop is None:
            return [], "invalid_slot_calibration", 0.0
        if matrix is None:
            return [], "no_templates", 0.0
        feature = (feature_fn or self._card_feature)(crop)
        if feature is None:
            return [], "insufficient_card_detail", 0.0

        # A single vectorized comparison with pre-normalized templates.
        scores = self.np.einsum("ij,j->i", matrix, feature)
        by_card = {}
        for name, score in zip(names, scores):
            by_card[name] = max(by_card.get(name, 0.0), min(1.0, float(score)))
        ranked = sorted(((score, name) for name, score in by_card.items()), reverse=True)
        best = ranked[0][0]
        runner_up = ranked[1][0] if len(ranked) > 1 else None
        if best <= 0 or best < threshold:
            return ranked, "below_threshold", 0.0
        if runner_up is None:
            return ranked, None, best
        margin = best - runner_up
        if margin < CARD_MARGIN:
            return ranked, "ambiguous", 0.0
        return ranked, None, best * (0.9 + 0.1 * min(1.0, margin / (2 * CARD_MARGIN)))

    def _validate_hsv_bounds(self, hsv_bounds):
        np = self.np
        try:
            bounds = np.asarray(hsv_bounds, dtype=float)
            valid = (bounds.shape == (2, 3) and np.isfinite(bounds).all()
                     and (bounds[0] >= 0).all() and (bounds[1] <= [179, 255, 255]).all()
                     and (bounds[0] <= bounds[1]).all())
            return bounds if valid else None
        except (TypeError, ValueError, OverflowError):
            return None

    def _elixir(self, crop, hsv_bounds, match_active, detailed):
        np = self.np
        bounds = self._validate_hsv_bounds(hsv_bounds)
        if crop is None or crop.shape[1] < ELIXIR_SEGMENTS or bounds is None:
            self.elixir_history.clear()
            error = "invalid_elixir_hsv" if bounds is None else "invalid_elixir_calibration"
            return 0, 0.0, {"error": error, "segment_coverage": [], "history": []}

        hsv = self.cv.cvtColor(crop, self.cv.COLOR_BGR2HSV)
        mask = self.cv.inRange(hsv, bounds[0], bounds[1])
        columns = np.count_nonzero(mask, axis=0) >= 0.35 * mask.shape[0]
        edges = np.rint(np.linspace(0, columns.size, ELIXIR_SEGMENTS + 1)).astype(int)
        coverage = np.add.reduceat(columns.astype(np.uint8), edges[:-1]) / np.diff(edges)

        costs = np.r_[0.0, np.cumsum(1.3 - 2 * coverage)].round(8)
        raw = int(costs.argmin())
        gap = float(np.partition(costs, 1)[1] - costs[raw])
        fit_error = float((1 - coverage[:raw]).sum() + coverage[raw:].sum())
        confidence = max(0.0, 1 - fit_error / ELIXIR_SEGMENTS) * min(1.0, gap / 0.60)
        gaps = np.flatnonzero(coverage[:raw] <= 0.2)
        reported = int(gaps[0]) if gaps.size else raw
        if gaps.size:
            confidence = min(confidence, 0.5)

        dim_fill = False
        if reported < ELIXIR_SEGMENTS and bounds[0, 2] > 0:
            left, right = edges[reported:reported + 2]
            dim_lower = bounds[0].copy()
            dim_lower[2] *= 0.5
            dim_mask = self.cv.inRange(hsv[:, left:right], dim_lower, bounds[1])
            dim_columns = np.count_nonzero(dim_mask, axis=0) >= 0.35 * mask.shape[0]
            dim_fill = coverage[reported] < 0.65 <= dim_columns.mean()
            if dim_fill:
                confidence = min(confidence, 0.5)

        if not match_active:
            self.elixir_history.clear()
        elif confidence >= 0.8:
            self.elixir_history.append(reported)
        elif confidence < 0.5 and self.elixir_history:
            reported = min(reported, int(median(self.elixir_history)))

        if not detailed:
            return reported, confidence, {}
        return reported, confidence, {
            "segment_coverage": coverage.round(4).tolist(),
            "raw_count": raw,
            "suspected_dim_fill": bool(dim_fill),
            "interior_gap": int(gaps[0]) + 1 if gaps.size else None,
            "fit_error": round(fit_error, 4),
            "fit_margin": round(gap, 4),
            "history": list(self.elixir_history),
            "hsv_bounds": bounds.tolist(),
        }

    def _detect_enemy_towers(self, frame, arena_box, active: bool) -> tuple[bool, bool]:
        if not active or arena_box is None:
            self._tower_seen_intact = [False, False]
            self._tower_gone_streak = [0, 0]
            self._tower_destroyed = [False, False]
            self._tower_confirmed_collapse = [False, False]
            self._tower_recover_streak = [0, 0]
            return False, False
        ax1, ay1, ax2, ay2 = arena_box
        aw, ah = ax2 - ax1, ay2 - ay1
        floor_crop = frame[
            ay1 + round(0.32 * ah):ay1 + round(0.42 * ah),
            ax1 + round(0.42 * aw):ax1 + round(0.58 * aw),
        ]
        floor_med = None
        if floor_crop.size > 0:
            fhsv = self.cv.cvtColor(floor_crop, self.cv.COLOR_BGR2HSV)
            med = self.np.median(fhsv.reshape(-1, 3), axis=0)
            if float(med[1]) >= 45:
                floor_med = med

        regions = (
            (ax1 + round(0.11 * aw), ay1 + round(0.085 * ah), ax1 + round(0.29 * aw), ay1 + round(0.24 * ah)),
            (ax1 + round(0.71 * aw), ay1 + round(0.085 * ah), ax1 + round(0.89 * aw), ay1 + round(0.24 * ah)),
        )
        core_regions = (
            (ax1 + round(0.14 * aw), ay1 + round(0.11 * ah), ax1 + round(0.26 * aw), ay1 + round(0.19 * ah)),
            (ax1 + round(0.74 * aw), ay1 + round(0.11 * ah), ax1 + round(0.86 * aw), ay1 + round(0.19 * ah)),
        )
        for idx, (x1, y1, x2, y2) in enumerate(regions):
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            hsv = self.cv.cvtColor(crop, self.cv.COLOR_BGR2HSV)
            red_mask = ((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 165)) & (hsv[:, :, 1] >= 95) & (hsv[:, :, 2] >= 75)
            red_frac = float(red_mask.mean())

            floor_like = None
            cx1, cy1, cx2, cy2 = core_regions[idx]
            core = frame[cy1:cy2, cx1:cx2]
            if floor_med is not None and core.size > 0:
                chsv = self.cv.cvtColor(core, self.cv.COLOR_BGR2HSV)
                dh = self.np.abs(chsv[:, :, 0].astype(self.np.int16) - int(floor_med[0]))
                ds = self.np.abs(chsv[:, :, 1].astype(self.np.int16) - int(floor_med[1]))
                dv = self.np.abs(chsv[:, :, 2].astype(self.np.int16) - int(floor_med[2]))
                floor_like = float(((dh <= 12) & (ds <= 50) & (dv <= 50)).mean())

            standing_nonred = floor_like is not None and floor_like < 0.42
            is_rubble_floor = floor_like is None or floor_like >= 0.48
            if red_frac >= 0.022 or standing_nonred:
                self._tower_gone_streak[idx] = 0
                if not self._tower_destroyed[idx]:
                    self._tower_seen_intact[idx] = True
                elif not self._tower_confirmed_collapse[idx] and (red_frac >= 0.03 or standing_nonred):
                    self._tower_recover_streak[idx] += 1
                    if self._tower_recover_streak[idx] >= 4:
                        self._tower_destroyed[idx] = False
                        self._tower_seen_intact[idx] = True
                        self._tower_recover_streak[idx] = 0
            elif red_frac < 0.012 and is_rubble_floor:
                self._tower_recover_streak[idx] = 0
                if not self._tower_destroyed[idx]:
                    self._tower_gone_streak[idx] += 1
                    if self._tower_seen_intact[idx] and self._tower_gone_streak[idx] >= 5:
                        self._tower_destroyed[idx] = True
                        self._tower_confirmed_collapse[idx] = True
                    elif not self._tower_seen_intact[idx] and self._tower_gone_streak[idx] >= 12:
                        self._tower_destroyed[idx] = True
        return self._tower_destroyed[0], self._tower_destroyed[1]

    def _build_threat_mask(self, crop, aw: int, ah: int, left_destroyed: bool = False, right_destroyed: bool = False):
        """Return morphologically closed crimson HP-bar mask excluding static towers and HUD banners."""
        hsv = self.cv.cvtColor(crop, self.cv.COLOR_BGR2HSV)
        # Strict crimson HP-bar mask: excludes orange/yellow rubble sparks and dark UI trim.
        red_mask = (((hsv[:, :, 0] <= 6) | (hsv[:, :, 0] >= 171))
                    & (hsv[:, :, 1] >= 158) & (hsv[:, :, 2] >= 145)).astype(self.np.uint8)
        exclusions = [
            (0.00, 0.00, 1.00, 0.07),
            (0.36, 0.01, 0.64, 0.16),
            (0.13, 0.79, 0.27, 0.88),
            (0.73, 0.79, 0.87, 0.88),
            (0.38, 0.85, 0.62, 0.99),
        ]
        if not left_destroyed:
            exclusions.append((0.04, 0.07, 0.33, 0.25))
        if not right_destroyed:
            exclusions.append((0.67, 0.07, 0.96, 0.25))
        for nx1, ny1, nx2, ny2 in exclusions:
            red_mask[round(ny1 * ah):round(ny2 * ah), round(nx1 * aw):round(nx2 * aw)] = 0
        kernel = self.np.ones((5, 7), dtype=self.np.uint8)
        return self.cv.morphologyEx(red_mask, self.cv.MORPH_CLOSE, kernel)

    @staticmethod
    def _suppress_red_toasts(all_blobs: list[tuple[float, float, float, float, int, int, int]]) -> set[int]:
        """Identify indices of horizontally aligned toast-text blobs (e.g. 'Not enough Elixir!')."""
        suppressed: set[int] = set()
        for i, (_, cy_i, _, _, _, _, _) in enumerate(all_blobs):
            if i in suppressed or not (0.60 <= cy_i <= 0.86):
                continue
            row = [
                j for j, (_, cy_j, _, _, _, _, _) in enumerate(all_blobs)
                if 0.60 <= cy_j <= 0.86 and abs(cy_j - cy_i) <= 0.028
            ]
            if len(row) >= 2:
                span_left = min(all_blobs[j][2] for j in row)
                span_right = max(all_blobs[j][3] for j in row)
                if (span_right - span_left) >= 0.20 and span_left < 0.55 and span_right > 0.45:
                    suppressed.update(row)
        return suppressed

    def _detect_enemy_threats(self, frame, arena_box, active: bool, left_destroyed: bool = False, right_destroyed: bool = False) -> list[EnemyThreat]:
        if not active or arena_box is None:
            return []
        ax1, ay1, ax2, ay2 = arena_box
        aw, ah = ax2 - ax1, ay2 - ay1
        if aw < 24 or ah < 32:
            return []
        closed = self._build_threat_mask(frame[ay1:ay2, ax1:ax2], aw, ah, left_destroyed, right_destroyed)
        num_labels, _, stats, centroids = self.cv.connectedComponentsWithStats(closed, connectivity=8)
        min_area = max(12, round(aw * ah * 0.00018))
        max_bw = max(32, round(aw * 0.14))
        max_bh = max(16, round(ah * 0.045))
        all_blobs: list[tuple[float, float, float, float, int, int, int]] = []
        for idx in range(1, num_labels):
            x, _, bw, bh, area = stats[idx]
            if area < min_area or bw < 5:
                continue
            cx = max(0.0, min(1.0, float(centroids[idx][0]) / aw))
            cy = max(0.0, min(1.0, float(centroids[idx][1]) / ah))
            all_blobs.append((cx, cy, float(x) / aw, float(x + bw) / aw, int(bw), int(bh), int(area)))

        suppressed = self._suppress_red_toasts(all_blobs)
        raw_found = [
            (cx, cy, area, bw / aw, bh / ah)
            for idx, (cx, cy, _, _, bw, bh, area) in enumerate(all_blobs)
            if idx not in suppressed and bw <= max_bw and bh <= max_bh and area <= aw * ah * 0.05
        ]
        raw_found.sort(key=lambda item: (item[1], -item[2]))
        found = []
        for candidate in raw_found:
            cx, cy = candidate[0], candidate[1]
            if any(abs(cx - kx) < 0.14 and abs(cy - ky) < 0.14 for kx, ky, *_ in found):
                continue
            found.append(candidate)
        found.sort(key=lambda item: (item[1], item[2]), reverse=True)
        threats: list[EnemyThreat] = []
        for cx, cy, _, bw_norm, _ in found[:1]:
            col = min(GRID_COLS, max(1, int(cx * GRID_COLS) + 1))
            row = min(len(GRID_ROWS) - 1, max(0, int(cy * len(GRID_ROWS))))
            lane = "left" if cx < 0.42 else "right" if cx > 0.58 else "center"
            severity = "high" if cy >= 0.50 else "medium" if cy >= 0.30 else "low"
            box_w = max(0.085, min(0.16, bw_norm * 1.45))
            box_h = max(0.095, min(0.175, box_w * 1.15))
            threats.append(EnemyThreat(
                zone=f"{GRID_ROWS[row]}{col}",
                x=round(cx, 4),
                y=round(cy, 4),
                w=round(box_w, 4),
                h=round(box_h, 4),
                lane=lane,
                severity=severity,
            ))
        return threats

    def _overlay(self, image, box, label, color):
        x1, y1, x2, y2 = box
        self.cv.rectangle(image, (x1, y1), (x2 - 1, y2 - 1), color, 2)
        if label:
            self.cv.putText(image, label, (x1, max(16, y1 - 6)),
                            self.cv.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    def _analyze_hand_slot(self, frame, box, bank, gray_bank, threshold, threshold_valid, valid):
        """Recognize a single calibrated hand slot using BGR templates with grayscale fallback."""
        if box is None or not threshold_valid:
            rejection = ("invalid_frame" if not valid else
                         "invalid_slot_calibration" if box is None else "invalid_card_threshold")
            return [], rejection, 0.0
        x1, y1, x2, y2 = box
        crop_box = frame[y1:y2, x1:x2]
        ranked, rejection, confidence = self._match_card_with_shifts(frame, box, bank, threshold)
        if rejection == "below_threshold" and gray_bank[1] is not None and crop_box.size > 0:
            mean_sat = float(self.cv.cvtColor(crop_box, self.cv.COLOR_BGR2HSV)[:, :, 1].mean())
            if mean_sat < 68.0:
                gray_thresh = max(0.76, threshold - 0.08)
                g_ranked, g_rej, g_conf = self._match_card_with_shifts(
                    frame, box, gray_bank, gray_thresh, feature_fn=self._card_gray_feature
                )
                if g_rej is None:
                    return g_ranked, None, g_conf
        return ranked, rejection, confidence

    def _analyze(self, frame, match_active, draw, diagnostics=None):
        valid = self._valid_frame(frame)
        height, width = frame.shape[:2] if valid else (0, 0)
        debug_img = frame.copy() if valid and draw else None
        bank = self._template_bank
        config = self.config
        arena = self._bounds_pixels(config.get("arena"), width, height) if valid else None
        active = match_active and arena is not None
        try:
            threshold = float(config.get("card_threshold", 0.88))
        except (TypeError, ValueError, OverflowError):
            threshold = float("nan")
        threshold_valid = isfinite(threshold) and 0 <= threshold <= 1
        if diagnostics is not None:
            diagnostics.update(template_count=len(bank[0]), card_threshold=threshold if threshold_valid else None,
                               card_margin=CARD_MARGIN, slots=[])
            if not valid:
                diagnostics["error"] = "invalid_frame"
            elif arena is None:
                diagnostics["error"] = "invalid_arena_calibration"

        if debug_img is not None and arena is not None:
            self._overlay(debug_img, arena, None, (255, 220, 0))

        gray_bank = getattr(self, "_gray_template_bank", ([], None))
        hand = []
        for index in range(4):
            box = self._bounds_pixels(self._slot_bounds(config, index), width, height) if valid else None
            ranked, rejection, confidence = self._analyze_hand_slot(
                frame, box, bank, gray_bank, threshold, threshold_valid, valid
            )
            name = ranked[0][1] if rejection is None else None
            hand.append(HandCard(slot=index + 1, card=name, cost=CARDS[name]["cost"] if name else None,
                                 confidence=round(confidence, 4)))
            if diagnostics is not None:
                diagnostics["slots"].append({
                    "slot": index + 1,
                    "candidates": [{"card": card, "score": round(score, 4)} for score, card in ranked[:3]],
                    "rejection": rejection,
                })
            if debug_img is not None and box is not None:
                color = (0, 230, 120) if name else (80, 80, 255)
                self._overlay(debug_img, box, f"S{index + 1}: {name or '?'} ({confidence:.0%})", color)

        elixir_box = self._bounds_pixels(config.get("elixir"), width, height) if valid else None
        crop = None
        if elixir_box is not None:
            x1, y1, x2, y2 = elixir_box
            crop = frame[y1:y2, x1:x2]
        elixir, confidence, elixir_details = self._elixir(
            crop, config.get("elixir_hsv", DEFAULT_HSV), active, diagnostics is not None
        )
        if diagnostics is not None:
            diagnostics["elixir"] = elixir_details
        if debug_img is not None and elixir_box is not None:
            label = f"Elixir: {elixir} ({confidence:.0%})" if "error" not in elixir_details else "Elixir: unavailable"
            self._overlay(debug_img, elixir_box, label, (220, 100, 255))

        enemy_left_destroyed, enemy_right_destroyed = self._detect_enemy_towers(frame, arena, active)
        enemy_threats = self._detect_enemy_threats(frame, arena, active, enemy_left_destroyed, enemy_right_destroyed)
        if debug_img is not None and arena is not None:
            ax1, ay1, ax2, ay2 = arena
            aw, ah = ax2 - ax1, ay2 - ay1
            self._overlay(debug_img, arena, None, (255, 220, 0))
            if enemy_left_destroyed or enemy_right_destroyed:
                pocket_txt = f"Pocket L:{'OPEN' if enemy_left_destroyed else 'LOCK'} R:{'OPEN' if enemy_right_destroyed else 'LOCK'}"
                self.cv.putText(debug_img, pocket_txt, (ax1 + 8, ay1 + 22),
                                self.cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 230, 120), 2)
            for t in enemy_threats:
                px, py = ax1 + round(t.x * aw), ay1 + round(t.y * ah)
                bw, bh = round(t.w * aw), round(t.h * ah)
                rx1, ry1 = px - bw // 2, py
                rx2, ry2 = rx1 + bw, ry1 + bh
                self.cv.rectangle(debug_img, (rx1, ry1), (rx2, ry2), (50, 60, 255), 2)
                self.cv.putText(debug_img, t.zone, (rx1, max(ay1 + 14, ry1 - 4)),
                                self.cv.FONT_HERSHEY_SIMPLEX, 0.45, (70, 80, 255), 2)

        state = GameState(timestamp=time(), match_active=active, connected=valid,
                          simulated=False, elixir=float(elixir), elixir_confidence=round(confidence, 4),
                          hand=hand, screen_width=width, screen_height=height,
                          enemy_left_destroyed=enemy_left_destroyed,
                          enemy_right_destroyed=enemy_right_destroyed,
                          enemy_threats=enemy_threats)
        return state, debug_img
