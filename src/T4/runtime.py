
"""T4 Tracking and Robustness runtime."""

from __future__ import annotations

import cv2
import numpy as np

from pathlib import Path
from dataclasses import dataclass

PROJECT_ROOT = Path(__file__).resolve().parents[2]

from . import t2_original
from .recognition_stability import cell_consensus, grid_signature, ShortGapVotes

t2_namespace = vars(t2_original)


from collections import Counter as Counter
from collections import deque as deque
from concurrent.futures.thread import ThreadPoolExecutor as ThreadPoolExecutor
from dataclasses import dataclass as dataclass
from dataclasses import replace as replace
from enum import Enum as Enum
from enum import auto as auto
from src.T3.fixtures import build_neighbor_map as build_neighbor_map
from src.T3.orientation import detect_orientation as detect_orientation
from src.T3.recognition import LetterReader as LetterReader
from src.T3.t2_bridge import T2Grid as T2Grid
from src.T3.t2_bridge import _pixel_edges as _pixel_edges
from src.T3.word_search import search_exact as search_exact
from time import perf_counter as perf_counter
import copy as copy
import cv2 as cv2
import numpy as np
import time as time

SM_MAX_OCCLUSION = 0.25
H_WORDS = ('CAMERA', 'PIXEL', 'KERNEL', 'FILTER', 'CORNER', 'VISION', 'MATRIX', 'EDGE', 'ROBOT')
G_MAX_RESULT_AGE_MS = 1500.0
G_MIN_READ_INTERVAL = 2
G_MAX_WORKERS = 1
MIN_BLUR_SCORE = 100.0
MAX_STABLE_MOTION = 2.0
T3_RECOGNITION_THRESHOLD = 'otsu'
T3_CELL_SIZE = 48
T3_UNKNOWN_CHARACTER = '?'
ILLUMINATION_TARGET_BRIGHTNESS = 220.0
ILLUMINATION_BACKGROUND_KERNEL = 51
ILLUMINATION_EPSILON = 1.0
T3_RECOGNITION_METHOD = 'chamfer'
OCCLUSION_MIN_CELL_VISIBILITY = 0.9
OCCLUSION_UNKNOWN_CHARACTER = '?'
H_MAX_OCCLUSION = 0.25
MIN_KNOWN_CELLS_RATIO = 1.0
UNKNOWN_CHARACTER = '?'
MATRIX_STABLE_FRAMES = 3
MIN_VOTE_CONFIDENCE = 0.8
VOTING_WINDOW_SIZE = 7
MIN_VOTING_FRAMES = 5
MAX_FB_ERROR = 1.0
LK_PARAMS = {'winSize': (21, 21), 'maxLevel': 3, 'criteria': (3, 30, 0.01)}
INTEGRATED_REFRESH_THRESHOLD = 120
INTEGRATED_MAX_FAILURES = 3
INTEGRATED_MIN_VISIBLE_RATIO = 0.75
MIN_HOMOGRAPHY_POINTS = 4
RANSAC_THRESHOLD = 3.0
FEATURE_PARAMS = {'maxCorners': 200, 'qualityLevel': 0.01, 'minDistance': 7, 'blockSize': 7}
MIN_INLIERS = 30
MIN_TRACKED_POINTS = 40
MIN_INLIER_RATIO = 0.7
MAX_REPROJECTION_ERROR = 2.0
INTEGRATED_REFRESH_INTERVAL = 5
INTEGRATED_DETECTION_INTERVAL = 5
GEOMETRY_EPSILON = 1e-06
GEOMETRY_FRAME_HEIGHT = 720
MAX_GRID_DIMENSION = 16
MIN_GRID_DIMENSION = 8
GEOMETRY_FRAME_WIDTH = 1280
MIN_CHANGED_CELLS = 1
E_NEW_PUZZLE_CONFIRMATIONS = 3
E_NEW_PUZZLE_CHANGE_RATIO = 0.3
SM_LOCK_STABLE_FRAMES = 5
SM_MAX_TRACKING_FAILURES = 3
illumination_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


from src.T3.recognition import LetterReader
from src.T3.templates import load_template_bank

T3_TEMPLATE_BANK_PATH = (
    PROJECT_ROOT / 'data/T3/templates/letter_templates.npz'
)

t3_template_bank = load_template_bank(
    T3_TEMPLATE_BANK_PATH
)

t3_letter_reader = LetterReader(
    t3_template_bank,
    threshold='otsu',
    method='chamfer'
)


class TrackingState(Enum):
    SEARCH = auto()
    LOCK = auto()
    READ = auto()
    TRACK = auto()
    LOST = auto()

class StateMachine:

    def __init__(self):
        self.state = TrackingState.SEARCH

        self.transitions = {
            TrackingState.SEARCH: {
                TrackingState.LOCK
            },
            TrackingState.LOCK: {
                TrackingState.READ,
                TrackingState.LOST
            },
            TrackingState.READ: {
                TrackingState.TRACK,
                TrackingState.LOST
            },
            TrackingState.TRACK: {
                TrackingState.READ,
                TrackingState.LOST
            },
            TrackingState.LOST: {
                TrackingState.SEARCH
            }
        }

    def transition(self, new_state):

        if new_state == self.state:
            return True

        if new_state not in self.transitions[self.state]:
            return False

        self.state = new_state
        return True

    def reset(self):
        self.state = TrackingState.SEARCH

    def get_state(self):
        return self.state

def create_grid_mask(gray, corners):
    p = np.asarray(corners, dtype=np.float32)
    if p.size != 8 or not np.isfinite(p).all(): return None
    p = p.reshape(4,2)
    if not cv2.isContourConvex(p) or cv2.contourArea(p) < 100: return None
    mask = np.zeros(gray.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.round(p).astype(np.int32), 255)
    return mask

def detect_tracking_points(gray, corners=None):
    mask = None if corners is None else create_grid_mask(gray, corners)
    if corners is not None and mask is None: return None
    return cv2.goodFeaturesToTrack(gray, mask=mask, **FEATURE_PARAMS)

def track_points(prev_gray, curr_gray, prev_points):
    if prev_points is None or not len(prev_points): return None,None
    p = np.asarray(prev_points,np.float32).reshape(-1,1,2)
    q,s,_ = cv2.calcOpticalFlowPyrLK(prev_gray,curr_gray,p,None,**LK_PARAMS)
    if q is None or s is None: return None,None
    valid = (s.ravel()==1) & np.isfinite(q).all(axis=(1,2))
    p,q = p[valid],q[valid]
    if not len(p): return None,None
    back,s,_ = cv2.calcOpticalFlowPyrLK(curr_gray,prev_gray,q,None,**LK_PARAMS)
    if back is None or s is None: return None,None
    valid = (s.ravel()==1) & (np.linalg.norm((back-p).reshape(-1,2),axis=1)<=MAX_FB_ERROR)
    h,w = curr_gray.shape[:2]; xy=q.reshape(-1,2)
    valid &= (xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
    if not valid.any(): return None,None
    return p[valid],q[valid]

def estimate_homography(good_old, good_new):

    # Validate input points
    if good_old is None or good_new is None:
        return None, None

    if len(good_old) != len(good_new):
        return None, None

    if len(good_old) < MIN_HOMOGRAPHY_POINTS:
        return None, None

    # Estimate homography using RANSAC
    H, mask = cv2.findHomography(
        good_old,
        good_new,
        cv2.RANSAC,
        RANSAC_THRESHOLD
    )

    # Validate homography
    if H is None or mask is None:
        return None, None

    if not np.isfinite(H).all():
        return None, None

    # Convert mask to boolean
    inlier_mask = mask.ravel().astype(bool)

    return H, inlier_mask

def evaluate_tracking_quality(
    H,
    tracked_count,
    inlier_count,
    inlier_ratio,
    reprojection_error,
    points=None, corners=None
):

    if H is None or not np.isfinite(H).all():
        return False, "Invalid Homography"

    if tracked_count < MIN_TRACKED_POINTS:
        return False, "Low Tracked Points"

    if inlier_count < MIN_INLIERS:
        return False, "Low Inliers"

    if inlier_ratio < MIN_INLIER_RATIO:
        return False, "Low Inlier Ratio"

    if (
        reprojection_error is None
        or not np.isfinite(reprojection_error)
    ):
        return False, "Invalid Reprojection Error"

    if reprojection_error > MAX_REPROJECTION_ERROR:
        return False, "High Reprojection Error"

    if points is not None or corners is not None:
        if points is None or corners is None or not spatial_distribution_ok(points,corners):
            return False, "Poor Spatial Distribution"
    return True, "Tracking Good"

def spatial_distribution_ok(points,corners):
    p=np.asarray(points,np.float32).reshape(-1,2)
    if len(p)<4: return False
    dst=np.array([[0,0],[1,0],[1,1],[0,1]],np.float32)
    H=cv2.getPerspectiveTransform(np.asarray(corners,np.float32).reshape(4,2),dst)
    q=cv2.perspectiveTransform(p.reshape(-1,1,2),H).reshape(-1,2)
    q=q[np.isfinite(q).all(axis=1)&(q>=0).all(axis=1)&(q<=1).all(axis=1)]
    if len(q)<4: return False
    quadrants=np.unique((q>=.5).astype(int),axis=0)
    return len(quadrants)>=3 and cv2.contourArea(cv2.convexHull(q))>=.20

def calculate_blur_score(gray,corners=None):
    if corners is None:
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mask=create_grid_mask(gray,corners)
    if mask is None: return 0.0
    mask=cv2.erode(mask,np.ones((5,5),np.uint8))
    values=cv2.Laplacian(gray,cv2.CV_64F)[mask>0]
    return float(values.var()) if values.size else 0.0

def evaluate_frame_stability(
    blur_score,
    motion_score
):

    clear_frame = blur_score >= MIN_BLUR_SCORE

    low_motion = motion_score <= MAX_STABLE_MOTION

    return clear_frame and low_motion

def calculate_point_motion(good_old, good_new):

    if good_old is None or good_new is None:
        return float("inf")

    if len(good_old) == 0:
        return float("inf")

    if len(good_old) != len(good_new):
        return float("inf")

    old_points = good_old.reshape(-1, 2)
    new_points = good_new.reshape(-1, 2)

    displacement = np.linalg.norm(
        new_points - old_points,
        axis=1
    )

    return float(np.median(displacement))

class TemporalVoter:

    def __init__(
        self,
        window_size=VOTING_WINDOW_SIZE,
        min_frames=MIN_VOTING_FRAMES,
        min_confidence=MIN_VOTE_CONFIDENCE
    ):
        if not 1 <= min_frames <= window_size:
            raise ValueError("Invalid voting window")

        if not 0.5 < min_confidence <= 1.0:
            raise ValueError("Invalid confidence threshold")

        self.window_size = window_size
        self.min_frames = min_frames
        self.min_confidence = min_confidence

        self.history = deque(maxlen=window_size)
        self.matrix_shape = None

    def reset(self):
        self.history.clear()
        self.matrix_shape = None

    def add_matrix(self, matrix, stable=True):

        # Reject unstable frames
        if not stable:
            return False

        matrix = np.asarray(matrix, dtype=str)

        # Validate matrix dimensions
        if matrix.ndim != 2:
            raise ValueError("Matrix must be two-dimensional")

        rows, cols = matrix.shape

        if rows != cols or not 8 <= rows <= 16:
            raise ValueError("Invalid grid dimensions")

        # Validate characters
        matrix = np.char.upper(matrix)

        valid_characters = set(
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ?"
        )

        if not all(
            char in valid_characters
            for char in matrix.flat
        ):
            raise ValueError("Invalid character detected")

        # Reset when grid dimensions change
        if self.matrix_shape != matrix.shape:
            self.reset()
            self.matrix_shape = matrix.shape

        self.history.append(matrix.copy())

        return True

    def is_ready(self):
        return len(self.history) >= self.min_frames

    def get_frame_count(self):
        return len(self.history)

    def get_consensus(self):

        if not self.is_ready():
            return None, None

        frames = np.stack(self.history, axis=0)

        rows, cols = self.matrix_shape

        result = np.full(
            (rows, cols),
            UNKNOWN_CHARACTER,
            dtype="<U1"
        )

        confidence = np.zeros(
            (rows, cols),
            dtype=np.float32
        )

        for row in range(rows):
            for col in range(cols):

                votes = frames[:, row, col].tolist()

                letter, score = cell_consensus(votes, self.min_frames, self.min_confidence)
                result[row, col] = letter
                confidence[row, col] = score

        return result, confidence

class MatrixStabilityMonitor:

    def __init__(
        self,
        required_frames=MATRIX_STABLE_FRAMES,
        min_known_ratio=MIN_KNOWN_CELLS_RATIO
    ):

        if required_frames < 1:
            raise ValueError("Invalid required frames")

        if not 0 < min_known_ratio <= 1:
            raise ValueError("Invalid known-cell ratio")

        self.required_frames = required_frames
        self.min_known_ratio = min_known_ratio

        self.previous_matrix = None
        self.accepted_matrix = None

        self.stable_count = 0
        self.known_ratio = 0.0
        self.stable = False

    def reset(self):

        self.previous_matrix = None
        self.accepted_matrix = None

        self.stable_count = 0
        self.known_ratio = 0.0
        self.stable = False

    def invalidate_candidate(self):

        self.previous_matrix = None
        self.stable_count = 0
        self.stable = False

    def calculate_known_ratio(self, matrix):

        known_cells = np.count_nonzero(
            matrix != UNKNOWN_CHARACTER
        )

        return float(known_cells / matrix.size)

    def update(self, matrix, frame_stable=True):

        # Reject missing or unstable observations
        if matrix is None or not frame_stable:

            self.invalidate_candidate()
            self.known_ratio = 0.0

            return False

        matrix = np.asarray(matrix, dtype=str)

        # Validate dimensions
        if matrix.ndim != 2:
            raise ValueError("Invalid matrix dimensions")

        rows, cols = matrix.shape

        if rows != cols or not 8 <= rows <= 16:
            raise ValueError("Invalid grid dimensions")

        # Validate characters
        matrix = np.char.upper(matrix)

        valid_characters = set(
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ?"
        )

        if not all(
            char in valid_characters
            for char in matrix.flat
        ):
            raise ValueError("Invalid character")

        # Calculate known-cell ratio
        self.known_ratio = self.calculate_known_ratio(
            matrix
        )

        if self.known_ratio < self.min_known_ratio:

            self.invalidate_candidate()

            return False

        # Compare with previous candidate
        if self.previous_matrix is None:

            self.stable_count = 1

        elif np.array_equal(
            matrix,
            self.previous_matrix
        ):

            self.stable_count += 1

        else:

            self.stable_count = 1

        self.previous_matrix = matrix.copy()

        # Check consecutive agreement
        self.stable = (
            self.stable_count >= self.required_frames
        )

        if self.stable:
            self.accepted_matrix = matrix.copy()

        return self.stable

    def is_stable(self):

        return self.stable

    def get_stable_matrix(self):

        if self.accepted_matrix is None:
            return None

        return self.accepted_matrix.copy()

    def get_status(self):

        return {
            "stable": self.stable,
            "stable_count": self.stable_count,
            "required_frames": self.required_frames,
            "known_ratio": self.known_ratio,
            "matrix_available":
                self.accepted_matrix is not None
        }

class MatrixChangeDetector:

    def __init__(
        self,
        min_changed_cells=MIN_CHANGED_CELLS
    ):

        if min_changed_cells < 1:
            raise ValueError("Invalid change threshold")

        self.min_changed_cells = min_changed_cells

        self.last_solved_matrix = None
        self.solve_count = 0

    def reset(self):

        self.last_solved_matrix = None
        self.solve_count = 0

    def validate_matrix(self, matrix):

        matrix = np.asarray(matrix, dtype=str)

        if matrix.ndim != 2:
            raise ValueError("Invalid matrix dimensions")

        rows, cols = matrix.shape

        if rows != cols or not 8 <= rows <= 16:
            raise ValueError("Invalid grid dimensions")

        matrix = np.char.upper(matrix)

        valid_characters = set(
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ?"
        )

        if not all(
            char in valid_characters
            for char in matrix.flat
        ):
            raise ValueError("Invalid character")

        return matrix

    def evaluate(self, matrix, stable=True):

        result = {
            "should_search": False,
            "changed": False,
            "changed_cells": 0,
            "change_ratio": 0.0,
            "reason": "Unknown"
        }

        # Reject missing matrices
        if matrix is None:

            result["reason"] = "Missing Matrix"

            return result

        # Reject unstable matrices
        if not stable:

            result["reason"] = "Unstable Matrix"

            return result

        matrix = self.validate_matrix(matrix)

        # Reject incomplete matrices
        if np.any(matrix == UNKNOWN_CHARACTER):

            result["reason"] = "Incomplete Matrix"

            return result

        # First valid matrix
        if self.last_solved_matrix is None:

            result.update({
                "should_search": True,
                "changed": True,
                "reason": "First Stable Matrix"
            })

            return result

        # Grid dimensions changed
        if matrix.shape != self.last_solved_matrix.shape:

            result.update({
                "should_search": True,
                "changed": True,
                "changed_cells": None,
                "change_ratio": None,
                "reason": "Grid Size Changed"
            })

            return result

        # Compare corresponding cells
        difference = (
            matrix != self.last_solved_matrix
        )

        changed_cells = int(
            np.count_nonzero(difference)
        )

        change_ratio = changed_cells / matrix.size

        changed = (
            changed_cells >= self.min_changed_cells
        )

        result.update({
            "should_search": changed,
            "changed": changed,
            "changed_cells": changed_cells,
            "change_ratio": float(change_ratio),
            "reason": (
                "Matrix Changed"
                if changed
                else "Matrix Unchanged"
            )
        })

        return result

    def mark_solved(self, matrix):

        matrix = self.validate_matrix(matrix)

        if np.any(matrix == UNKNOWN_CHARACTER):
            raise ValueError("Cannot save incomplete matrix")

        self.last_solved_matrix = matrix.copy()

        self.solve_count += 1

    def get_last_solved_matrix(self):

        if self.last_solved_matrix is None:
            return None

        return self.last_solved_matrix.copy()

def measure_grid_geometry(
    corners,
    grid_size,
    frame_width=GEOMETRY_FRAME_WIDTH,
    frame_height=GEOMETRY_FRAME_HEIGHT
):

    corners = validate_geometry_corners(corners)

    if frame_width <= 0 or frame_height <= 0:

        raise ValueError("Invalid frame dimensions")

    edges = calculate_edge_lengths(corners)

    grid_width = (
        edges["top"] + edges["bottom"]
    ) / 2.0

    grid_height = (
        edges["left"] + edges["right"]
    ) / 2.0

    grid_area = abs(
        cv2.contourArea(
            corners.reshape(-1, 1, 2)
        )
    )

    rotation_angle = calculate_rotation_angle(
        corners
    )

    perspective = calculate_perspective_distortion(
        corners
    )

    cell_sizes = calculate_projected_cell_sizes(
        corners,
        grid_size
    )

    # Calculate visible grid area inside the frame
    frame_polygon = np.array([
        [0, 0],
        [frame_width, 0],
        [frame_width, frame_height],
        [0, frame_height]
    ], dtype=np.float32)

    visible_area, _ = cv2.intersectConvexConvex(
        corners,
        frame_polygon
    )

    frame_area = frame_width * frame_height

    frame_coverage = visible_area / frame_area

    return {
        "grid_size": grid_size,
        "grid_width": float(grid_width),
        "grid_height": float(grid_height),
        "grid_area": float(grid_area),
        "visible_grid_area": float(visible_area),
        "rotation_angle": rotation_angle,

        "min_cell_size":
            cell_sizes["min_cell_size"],

        "max_cell_size":
            cell_sizes["max_cell_size"],

        "mean_cell_size":
            cell_sizes["mean_cell_size"],

        "mean_cell_width":
            cell_sizes["mean_cell_width"],

        "mean_cell_height":
            cell_sizes["mean_cell_height"],

        "perspective_distortion":
            perspective["distortion_score"],

        "horizontal_ratio":
            perspective["horizontal_ratio"],

        "vertical_ratio":
            perspective["vertical_ratio"],

        "frame_coverage":
            float(frame_coverage),

        "projected_points":
            cell_sizes["projected_points"]
    }

def validate_geometry_corners(corners):

    corners = np.asarray(
        corners,
        dtype=np.float32
    )

    if corners.shape not in [(4, 2), (4, 1, 2)]:

        raise ValueError("Four grid corners are required")

    corners = corners.reshape(4, 2)

    if not np.isfinite(corners).all():

        raise ValueError("Invalid corner coordinates")

    contour = corners.reshape(-1, 1, 2)

    if not cv2.isContourConvex(contour):

        raise ValueError("Invalid convex quadrilateral")

    area = abs(cv2.contourArea(contour))

    if area <= GEOMETRY_EPSILON:

        raise ValueError("Degenerate grid geometry")

    return corners

def calculate_perspective_distortion(corners):

    edges = calculate_edge_lengths(corners)

    horizontal_ratio = (
        min(edges["top"], edges["bottom"])
        /
        max(edges["top"], edges["bottom"])
    )

    vertical_ratio = (
        min(edges["left"], edges["right"])
        /
        max(edges["left"], edges["right"])
    )

    distortion = 1.0 - min(
        horizontal_ratio,
        vertical_ratio
    )

    return {
        "horizontal_ratio": float(horizontal_ratio),
        "vertical_ratio": float(vertical_ratio),
        "distortion_score": float(distortion)
    }

def calculate_edge_lengths(corners):

    corners = validate_geometry_corners(corners)

    tl, tr, br, bl = corners

    return {
        "top": float(np.linalg.norm(tr - tl)),
        "right": float(np.linalg.norm(br - tr)),
        "bottom": float(np.linalg.norm(br - bl)),
        "left": float(np.linalg.norm(bl - tl))
    }

def calculate_projected_cell_sizes(
    corners,
    grid_size
):

    corners = validate_geometry_corners(corners)

    if not isinstance(grid_size, (int, np.integer)):

        raise ValueError("Grid size must be an integer")

    if not MIN_GRID_DIMENSION <= grid_size <= MAX_GRID_DIMENSION:

        raise ValueError("Unsupported grid size")

    # Ideal grid coordinate system
    ideal_corners = np.array([
        [0, 0],
        [grid_size, 0],
        [grid_size, grid_size],
        [0, grid_size]
    ], dtype=np.float32)

    # Map ideal grid coordinates to camera coordinates
    H = cv2.getPerspectiveTransform(
        ideal_corners,
        corners
    )

    if not np.isfinite(H).all():

        raise ValueError("Invalid homography")

    # Generate all grid intersections
    coordinates = np.arange(
        grid_size + 1,
        dtype=np.float32
    )

    x, y = np.meshgrid(
        coordinates,
        coordinates
    )

    grid_points = np.stack(
        [x, y],
        axis=-1
    )

    projected = cv2.perspectiveTransform(
        grid_points.reshape(-1, 1, 2),
        H
    )

    projected = projected.reshape(
        grid_size + 1,
        grid_size + 1,
        2
    )

    if not np.isfinite(projected).all():

        raise ValueError("Invalid projected grid")

    # Horizontal cell edges
    horizontal_edges = np.linalg.norm(
        projected[:, 1:] - projected[:, :-1],
        axis=-1
    )

    # Vertical cell edges
    vertical_edges = np.linalg.norm(
        projected[1:, :] - projected[:-1, :],
        axis=-1
    )

    # Collect all projected edge lengths
    all_edges = np.concatenate([
        horizontal_edges.ravel(),
        vertical_edges.ravel()
    ])

    return {
        "min_cell_size": float(np.min(all_edges)),
        "max_cell_size": float(np.max(all_edges)),
        "mean_cell_size": float(np.mean(all_edges)),
        "mean_cell_width": float(np.mean(horizontal_edges)),
        "mean_cell_height": float(np.mean(vertical_edges)),
        "projected_points": projected
    }

def calculate_rotation_angle(corners):

    corners = validate_geometry_corners(corners)

    tl, tr = corners[0], corners[1]

    dx = float(tr[0] - tl[0])
    dy = float(tr[1] - tl[1])

    angle = np.degrees(
        np.arctan2(dy, dx)
    )

    return float(angle)

def protect_occluded_cells(
    matrix,
    cell_visibility
):

    matrix = np.asarray(matrix)

    if matrix.ndim != 2:
        raise ValueError("Expected a 2D matrix")

    if matrix.shape != cell_visibility.shape:
        raise ValueError("Matrix and visibility shapes must match")

    if (
        not np.isfinite(cell_visibility).all()
        or np.any(cell_visibility < 0)
        or np.any(cell_visibility > 1)
    ):
        raise ValueError("Invalid cell visibility")

    protected_matrix = matrix.astype("<U1").copy()

    unreliable_cells = (
        cell_visibility
        < OCCLUSION_MIN_CELL_VISIBILITY
    )

    protected_matrix[unreliable_cells] = (
        OCCLUSION_UNKNOWN_CHARACTER
    )

    return protected_matrix

def normalize_illumination(gray):

    validate_illumination_image(gray)

    background = estimate_illumination_background(
        gray
    )

    gray_float = gray.astype(np.float32)

    background_float = background.astype(
        np.float32
    )

    denominator = np.maximum(
        background_float,
        ILLUMINATION_EPSILON
    )

    normalized = (
        gray_float / denominator
    ) * ILLUMINATION_TARGET_BRIGHTNESS

    normalized = np.clip(
        normalized,
        0,
        255
    ).astype(np.uint8)

    return normalized

def validate_illumination_image(gray):

    if not isinstance(gray, np.ndarray):
        raise ValueError("Expected NumPy array")

    if gray.ndim != 2:
        raise ValueError("Expected grayscale image")

    if gray.size == 0:
        raise ValueError("Empty image")

    if gray.dtype != np.uint8:
        raise ValueError("Expected uint8 image")

def estimate_illumination_background(gray):

    validate_illumination_image(gray)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (
            ILLUMINATION_BACKGROUND_KERNEL,
            ILLUMINATION_BACKGROUND_KERNEL
        )
    )

    background = cv2.morphologyEx(
        gray,
        cv2.MORPH_CLOSE,
        kernel
    )

    background = cv2.GaussianBlur(
        background,
        (21, 21),
        0
    )

    return background

def enhance_local_contrast(gray):

    validate_illumination_image(gray)

    enhanced = illumination_clahe.apply(gray)

    return enhanced

def validate_t2_geometry(geometry):

    H = geometry["homography_matrix"]

    H_inv = geometry[
        "inverse_homography_matrix"
    ]

    corners = geometry["source_points"]

    destination = geometry[
        "destination_points"
    ]

    rows = geometry["grid_rows"]

    cols = geometry["grid_columns"]

    width = geometry["warp_width"]

    height = geometry["warp_height"]

    row_bounds = geometry["row_boundaries"]

    col_bounds = geometry["column_boundaries"]

    row_centers = geometry["row_centers"]

    col_centers = geometry["column_centers"]

    tests = {}

    tests["Homography Shape"] = (
        H.shape == (3, 3)
    )

    tests["Inverse Homography Shape"] = (
        H_inv.shape == (3, 3)
    )

    tests["Finite Geometry Values"] = all(
        np.isfinite(value).all()

        for value in geometry.values()

        if isinstance(value, np.ndarray)
    )

    tests["Source Corners Shape"] = (
        corners.shape == (4, 2)
    )

    tests["Destination Corners Shape"] = (
        destination.shape == (4, 2)
    )

    tests["Valid Grid Dimensions"] = (
        8 <= rows <= 16
        and 8 <= cols <= 16
        and rows == cols
    )

    tests["Valid Warp Dimensions"] = (
        width > 0
        and height > 0
    )

    tests["Row Boundaries Count"] = (
        row_bounds.shape == (rows + 1,)
    )

    tests["Column Boundaries Count"] = (
        col_bounds.shape == (cols + 1,)
    )

    tests["Increasing Row Boundaries"] = (
        np.all(np.diff(row_bounds) > 0)
    )

    tests["Increasing Column Boundaries"] = (
        np.all(np.diff(col_bounds) > 0)
    )

    tests["Boundaries Inside Warp"] = (
        row_bounds.size > 0
        and col_bounds.size > 0
        and row_bounds[0] >= 0
        and row_bounds[-1] <= height
        and col_bounds[0] >= 0
        and col_bounds[-1] <= width
    )

    tests["Valid Cell Centers"] = (
        row_centers.shape == (rows,)
        and col_centers.shape == (cols,)
    )

    if not all(tests.values()):

        return tests, None

    tests["Convex Source Grid"] = (
        cv2.isContourConvex(
            np.ascontiguousarray(
                corners,
                dtype=np.float32
            )
        )
    )

    identity = H @ H_inv

    tests["Homography Inverse Consistency"] = (
        np.isfinite(identity).all()
        and abs(identity[2, 2]) > 1e-10
        and np.allclose(
            identity / identity[2, 2],
            np.eye(3),
            atol=1e-5
        )
    )

    projected = cv2.perspectiveTransform(
        corners.reshape(-1, 1, 2).astype(
            np.float32
        ),
        H
    ).reshape(-1, 2)

    errors = np.linalg.norm(
        projected - destination,
        axis=1
    )

    corner_error = float(
        np.mean(errors)
    )

    tests["Corner Reprojection Accuracy"] = (
        np.isfinite(corner_error)
        and corner_error <= 1.0
    )

    return tests, corner_error

def initialize_tracking_from_t2(frame, geometry):

    if frame is None or frame.size == 0:
        raise ValueError("Invalid reference frame")

    validation, _ = validate_t2_geometry(geometry)

    if not all(validation.values()):
        raise ValueError("Invalid T2 geometry")

    if frame.ndim == 3:
        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )
    else:
        gray = frame.copy()

    corners = geometry[
        "source_points"
    ].astype(np.float32)

    points = detect_tracking_points(
        gray,
        corners
    )

    if (
        points is None
        or len(points) < MIN_TRACKED_POINTS
    ):
        raise RuntimeError(
            "Insufficient tracking points inside T2 grid"
        )

    tracking_data = {
        "prev_gray": gray.copy(),

        "prev_points": points.copy(),

        "corners": corners.copy(),

        "homography_matrix":
            geometry["homography_matrix"].copy(),

        "inverse_homography_matrix":
            geometry["inverse_homography_matrix"].copy(),

        "grid_rows": geometry["grid_rows"],

        "grid_columns": geometry["grid_columns"],

        "warp_width": geometry["warp_width"],

        "warp_height": geometry["warp_height"],

        "destination_points":
            geometry["destination_points"].copy(),

        "row_centers":
            geometry["row_centers"].copy(),

        "column_centers":
            geometry["column_centers"].copy(),

        "row_boundaries":
            geometry["row_boundaries"].copy(),

        "column_boundaries":
            geometry["column_boundaries"].copy(),

        "initialized": True
    }

    return tracking_data

def update_t2_tracking_geometry(
    tracking_data,
    H_motion
):

    if H_motion is None:
        raise ValueError("Missing motion homography")

    H_motion = np.asarray(
        H_motion,
        dtype=np.float64
    )

    if (
        H_motion.shape != (3, 3)
        or not np.isfinite(H_motion).all()
    ):
        raise ValueError("Invalid motion homography")

    if np.linalg.matrix_rank(H_motion) < 3:
        raise ValueError("Singular motion homography")

    H_motion_inv = np.linalg.inv(H_motion)

    H_old = tracking_data[
        "homography_matrix"
    ]

    H_new = H_old @ H_motion_inv

    if abs(H_new[2, 2]) < 1e-10:
        raise ValueError("Invalid updated homography")

    H_new = H_new / H_new[2, 2]

    H_new_inv = np.linalg.inv(H_new)

    new_corners = cv2.perspectiveTransform(

        tracking_data["corners"]
        .reshape(-1, 1, 2)
        .astype(np.float32),

        H_motion

    ).reshape(4, 2)

    if not np.isfinite(new_corners).all():
        raise ValueError("Invalid updated corners")

    if not cv2.isContourConvex(
        np.ascontiguousarray(
            new_corners,
            dtype=np.float32
        )
    ):
        raise ValueError("Non-convex updated grid")

    if cv2.contourArea(new_corners) <= 1.0:
        raise ValueError("Degenerate updated grid")

    updated_data = {
        key: (
            value.copy()
            if isinstance(value, np.ndarray)
            else value
        )

        for key, value in tracking_data.items()
    }

    updated_data["corners"] = new_corners

    updated_data["homography_matrix"] = H_new

    updated_data[
        "inverse_homography_matrix"
    ] = H_new_inv

    return updated_data

def detect_live_t2_geometry(frame, candidate_max_width=640):

    if frame is None or frame.size == 0:
        return None

    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected a BGR frame")

    # Original T2 functions
    find_candidates = t2_namespace[
        "find_geometric_candidates"
    ]

    validate_content = t2_namespace[
        "validate_grid_content"
    ]

    order_points = t2_namespace[
        "rejection_order_points"
    ]

    refine_corners = t2_namespace[
        "t2_refine_corners"
    ]

    calculate_dimensions = t2_namespace[
        "calculate_quad_dimensions"
    ]

    extract_bands = t2_namespace[
        "extract_projection_bands"
    ]

    validate_structure = t2_namespace[
        "validate_grid_structure"
    ]

    compute_boundaries = t2_namespace[
        "t2_compute_boundaries"
    ]

    # Prepare binary image
    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        10
    )

    # Detect original T2 candidates
    # T1: find candidate contours on a smaller image, validate/refine at full resolution.
    fh, fw = frame.shape[:2]
    if candidate_max_width and fw > candidate_max_width:
        dh = max(1, round(fh * candidate_max_width / fw))
        small = cv2.resize(frame, (candidate_max_width, dh), interpolation=cv2.INTER_AREA)
        counts, candidates = find_candidates(small)
        scale = np.array([fw / candidate_max_width, fh / dh], np.float32)
        for candidate in candidates:
            candidate["corners"] = (candidate["corners"] + .5) * scale - .5
            candidate["area"] *= float(np.prod(scale))
    else:
        counts, candidates = find_candidates(frame)

    accepted_geometries = []

    for candidate in candidates:

        corners = order_points(
            candidate["corners"]
        )

        # Reject invalid corner ordering
        if len(np.unique(corners, axis=0)) != 4:
            continue

        if not cv2.isContourConvex(
            corners.astype(np.float32)
        ):
            continue

        # Original T2 content validation
        validation = validate_content(
            candidate,
            binary
        )

        if not validation["accepted"]:
            continue

        detected_rows, detected_columns = (
            validation["grid_size"]
        )

        if detected_rows != detected_columns:
            continue

        # Original T2 sub-pixel refinement
        corners, refined, movement = refine_corners(
            frame,
            corners
        )

        corners = np.asarray(
            corners,
            dtype=np.float32
        ).reshape(4, 2)

        width, height = calculate_dimensions(
            corners
        )

        if min(width, height) < 100:
            continue

        # Square canonical grid
        warp_size = int(round(
            (width + height) / 2
        ))

        destination = np.array([
            [0, 0],
            [warp_size - 1, 0],
            [warp_size - 1, warp_size - 1],
            [0, warp_size - 1]
        ], dtype=np.float32)

        H = cv2.getPerspectiveTransform(
            corners,
            destination
        )

        if (
            not np.isfinite(H).all()
            or np.linalg.matrix_rank(H) < 3
        ):
            continue

        H_inv = np.linalg.inv(H)

        warped_binary = cv2.warpPerspective(
            binary,
            H,
            (warp_size, warp_size),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255
        )

        # Same border exclusion used by T2
        margin = int(warp_size * 0.035)

        region = warped_binary[
            margin:warp_size - margin,
            margin:warp_size - margin
        ]

        if region.size == 0:
            continue

        ink_mask = (
            region < 128
        ).astype(np.uint8)

        horizontal_projection = np.sum(
            ink_mask,
            axis=1
        )

        vertical_projection = np.sum(
            ink_mask,
            axis=0
        )

        def get_centers(profile):

            length = len(profile)

            _, _, bands = extract_bands(
                profile,
                threshold_ratio=0.18,
                smoothing_window=max(
                    3, round(length * 0.013)
                ),
                max_gap=max(
                    3, round(length * 0.016)
                ),
                min_band_width=max(
                    4, round(length * 0.012)
                )
            )

            return np.array([
                (start + end - 1) / 2
                for start, end in bands
            ], dtype=np.float32)

        row_centers = get_centers(
            horizontal_projection
        )

        column_centers = get_centers(
            vertical_projection
        )

        structure = validate_structure(
            row_centers,
            column_centers
        )

        if not structure["valid"]:
            continue

        rows = len(row_centers)
        columns = len(column_centers)

        if rows != columns:
            continue

        if (
            rows != detected_rows
            or columns != detected_columns
        ):
            continue

        # Convert region coordinates to warp coordinates
        row_centers += margin
        column_centers += margin

        row_boundaries = compute_boundaries(
            row_centers,
            warp_size
        )

        column_boundaries = compute_boundaries(
            column_centers,
            warp_size
        )

        geometry = {
            "homography_matrix": H,

            "inverse_homography_matrix": H_inv,

            "source_points": corners,

            "destination_points": destination,

            "row_centers": row_centers,

            "column_centers": column_centers,

            "row_boundaries": row_boundaries,

            "column_boundaries": column_boundaries,

            "grid_rows": rows,

            "grid_columns": columns,

            "warp_width": warp_size,

            "warp_height": warp_size,

            "occupied_cells_ratio":
                validation["occupied_cells_ratio"],

            "corner_refined": bool(refined),

            "candidate_area": candidate["area"]
        }

        geometry_tests, _ = validate_t2_geometry(
            geometry
        )

        if not all(geometry_tests.values()):
            continue

        accepted_geometries.append(geometry)

    if not accepted_geometries:
        # Keep the original full-resolution detection as a recovery fallback.
        if candidate_max_width and fw > candidate_max_width:
            return detect_live_t2_geometry(frame, candidate_max_width=None)
        return None

    # Select by content quality, then area
    best_geometry = max(
        accepted_geometries,
        key=lambda item: (
            item["occupied_cells_ratio"],
            item["candidate_area"]
        )
    )

    return best_geometry

class IntegratedT2T4Tracker:

    def __init__(self):

        self.reset()

    def reset(self):

        self.tracking_data = None

        self.initialized = False

        self.total_frames = 0

        self.successful_frames = 0

        self.failed_frames = 0

        self.consecutive_failures = 0

        self.full_detection_count = 0

        self.successful_detections = 0

        self.feature_refresh_count = 0

        self.tracking_attempts = 0

        self.tracking_losses = 0

        self.recovery_count = 0

        self.last_detection_frame = -1000

        self.last_refresh_frame = 0

        self.processing_times = []

        self.detection_times = []

        self.recovery_times = []

        self.recovery_start = None

        self.last_result = None

    # ---------------------------------------
    # Full T2 grid detection
    # ---------------------------------------

    def initialize(self, frame):

        self.full_detection_count += 1

        self.last_detection_frame = (
            self.total_frames
        )

        start = time.perf_counter()

        geometry = detect_live_t2_geometry(
            frame
        )

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        self.detection_times.append(elapsed)

        if geometry is None:

            return False

        try:

            tracking_data = (
                initialize_tracking_from_t2(
                    frame,
                    geometry
                )
            )

        except (ValueError, RuntimeError, cv2.error):

            return False

        if not spatial_distribution_ok(tracking_data["prev_points"], tracking_data["corners"]):
            return False

        self.tracking_data = tracking_data

        self.initialized = True

        self.consecutive_failures = 0

        self.successful_detections += 1

        self.last_refresh_frame = (
            self.total_frames
        )

        if self.recovery_start is not None:

            recovery_ms = (
                time.perf_counter()
                - self.recovery_start
            ) * 1000

            self.recovery_times.append(
                recovery_ms
            )

            self.recovery_count += 1

            self.recovery_start = None

        return True

    def recover_from_geometry(self, frame, geometry):
        """Seed LK with current, independently verified keyframe geometry."""
        if self.initialized:
            return False
        try:
            data = initialize_tracking_from_t2(frame, geometry)
            if not spatial_distribution_ok(data["prev_points"], data["corners"]):
                return False
        except (ValueError, RuntimeError, cv2.error, np.linalg.LinAlgError):
            return False
        self.tracking_data = data
        self.initialized = True
        self.consecutive_failures = 0
        self.last_detection_frame = self.total_frames
        self.last_refresh_frame = self.total_frames
        if self.recovery_start is not None:
            self.recovery_times.append((time.perf_counter()-self.recovery_start)*1000)
            self.recovery_count += 1
            self.recovery_start = None
        return True

    # ---------------------------------------
    # Process a new frame
    # ---------------------------------------

    def update(self, frame):

        start = time.perf_counter()

        self.total_frames += 1

        result = {

            "initialized": False,

            "tracking_good": False,

            "geometry_valid": False,

            "full_detection": False,

            "feature_refreshed": False,

            "tracked_count": 0,

            "inlier_count": 0,

            "inlier_ratio": 0.0,

            "reprojection_error": None,

            "blur_score": None,

            "motion_score": None,

            "stable": False,

            "reason": "Searching"
        }

        if frame is None or frame.size == 0:

            return self.register_failure(
                result,
                "Invalid Frame",
                start
            )

        # -----------------------------------
        # Search / initialization
        # -----------------------------------

        if not self.initialized:

            elapsed_frames = (
                self.total_frames
                - self.last_detection_frame
            )

            if (
                elapsed_frames
                >= INTEGRATED_DETECTION_INTERVAL
            ):

                result["full_detection"] = True

                initialized = self.initialize(
                    frame
                )

                if initialized:

                    result.update({

                        "initialized": True,

                        "geometry_valid": True,

                        "tracked_count": len(
                            self.tracking_data[
                                "prev_points"
                            ]
                        ),

                        "reason": "Grid Initialized"
                    })

                else:

                    result["reason"] = (
                        "No Valid Grid"
                    )

            else:

                result["reason"] = (
                    "Waiting for Detection Retry"
                )

            return self.finalize_result(
                result,
                start
            )

        # -----------------------------------
        # Optical flow
        # -----------------------------------

        self.tracking_attempts += 1

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        data = self.tracking_data

        if gray.shape != data["prev_gray"].shape:

            return self.register_failure(
                result,
                "Frame Size Changed",
                start
            )

        good_old, good_new = track_points(

            data["prev_gray"],

            gray,

            data["prev_points"]
        )

        if good_old is None or good_new is None:

            return self.register_failure(
                result,
                "Optical Flow Failed",
                start
            )

        tracked_count = len(good_new)

        result["tracked_count"] = tracked_count

        # -----------------------------------
        # Homography estimation
        # -----------------------------------

        H_motion, inlier_mask = (
            estimate_homography(
                good_old,
                good_new
            )
        )

        if H_motion is None or inlier_mask is None:

            return self.register_failure(
                result,
                "Homography Failed",
                start
            )

        inlier_mask = np.asarray(
            inlier_mask,
            dtype=bool
        ).reshape(-1)

        inlier_count = int(
            np.count_nonzero(inlier_mask)
        )

        if inlier_count == 0:

            return self.register_failure(
                result,
                "No Homography Inliers",
                start
            )

        inlier_ratio = (
            inlier_count / tracked_count
        )

        projected = cv2.perspectiveTransform(

            good_old[inlier_mask]
            .reshape(-1, 1, 2)
            .astype(np.float32),

            H_motion
        )

        errors = np.linalg.norm(

            projected.reshape(-1, 2)

            - good_new[inlier_mask]
            .reshape(-1, 2),

            axis=1
        )

        reprojection_error = float(
            np.mean(errors)
        )

        result.update({

            "inlier_count": inlier_count,

            "inlier_ratio": inlier_ratio,

            "reprojection_error":
                reprojection_error
        })

        # -----------------------------------
        # Tracking quality evaluation
        # -----------------------------------

        tracking_good, reason = (
            evaluate_tracking_quality(

                H_motion,

                tracked_count,

                inlier_count,

                inlier_ratio,

                reprojection_error,
                points=good_old[inlier_mask],
                corners=data["corners"]
            )
        )

        if not tracking_good:

            return self.register_failure(
                result,
                reason,
                start
            )

        # -----------------------------------
        # Update T2 geometry
        # -----------------------------------

        try:

            updated_data = (
                update_t2_tracking_geometry(
                    data,
                    H_motion
                )
            )

            corners = updated_data["corners"]

            geometry_metrics = (
                measure_grid_geometry(

                    corners,

                    updated_data["grid_rows"],

                    frame_width=gray.shape[1],

                    frame_height=gray.shape[0]
                )
            )

        except (
            ValueError,
            cv2.error,
            np.linalg.LinAlgError
        ):

            return self.register_failure(
                result,
                "Invalid Updated Geometry",
                start
            )

        visible_ratio = (

            geometry_metrics["visible_grid_area"]

            / geometry_metrics["grid_area"]
        )

        if (
            visible_ratio
            < INTEGRATED_MIN_VISIBLE_RATIO
        ):

            return self.register_failure(
                result,
                "Grid Outside Frame",
                start
            )

        # -----------------------------------
        # Frame stability
        # -----------------------------------

        blur_score = calculate_blur_score(
            gray,
            corners
        )

        motion_score = calculate_point_motion(

            good_old[inlier_mask],

            good_new[inlier_mask]
        )

        stable = evaluate_frame_stability(

            blur_score,

            motion_score
        )

        # -----------------------------------
        # Update previous tracking data
        # -----------------------------------

        updated_data["prev_gray"] = (
            gray.copy()
        )

        updated_data["prev_points"] = (

            good_new[inlier_mask]

            .reshape(-1, 1, 2)

            .astype(np.float32)
        )

        # -----------------------------------
        # Lightweight feature refresh
        # -----------------------------------

        refresh_elapsed = (

            self.total_frames

            - self.last_refresh_frame
        )

        current_points = len(
            updated_data["prev_points"]
        )

        if (

            current_points
            < INTEGRATED_REFRESH_THRESHOLD

            and refresh_elapsed
            >= INTEGRATED_REFRESH_INTERVAL
        ):

            fresh_points = (
                detect_tracking_points(
                    gray,
                    corners
                )
            )

            if (

                fresh_points is not None

                and len(fresh_points)
                > current_points
                and spatial_distribution_ok(fresh_points, corners)
            ):

                updated_data["prev_points"] = (
                    fresh_points.copy()
                )

                self.feature_refresh_count += 1

                self.last_refresh_frame = (
                    self.total_frames
                )

                result["feature_refreshed"] = True

        # Periodic independent geometry check (not feature refresh).
        # Keep the canonical cell coordinates and corner correspondence.
        result["drift_check"] = "NOT_DUE"
        if self.total_frames - self.last_detection_frame >= 60:
            self.last_detection_frame = self.total_frames
            self.full_detection_count += 1
            result["full_detection"] = True
            detection_start = time.perf_counter()
            try:
                detected = detect_live_t2_geometry(frame)
                corrected, drift = self.correct_drift(updated_data, detected)
                result["drift_corner_error_px"] = drift
                if corrected is not None:
                    fresh = detect_tracking_points(gray, corrected["corners"])
                    if (fresh is not None and len(fresh) >= MIN_TRACKED_POINTS
                            and spatial_distribution_ok(fresh, corrected["corners"])):
                        corrected["prev_gray"] = gray.copy()
                        corrected["prev_points"] = fresh.copy()
                        candidate_metrics = measure_grid_geometry(corrected["corners"], corrected["grid_rows"],
                            frame_width=gray.shape[1], frame_height=gray.shape[0])
                        candidate_visible = candidate_metrics["visible_grid_area"] / candidate_metrics["grid_area"]
                        if candidate_visible < INTEGRATED_MIN_VISIBLE_RATIO:
                            raise ValueError("Anchor outside frame")
                        updated_data = corrected
                        corners = corrected["corners"]
                        geometry_metrics = candidate_metrics
                        visible_ratio = candidate_visible
                        self.successful_detections += 1
                        self.last_refresh_frame = self.total_frames
                        result["drift_check"] = "CORRECTED"
                    else:
                        result["drift_check"] = "INSUFFICIENT_ANCHOR_POINTS"
                else:
                    result["drift_check"] = "NO_COMPATIBLE_ANCHOR"
            except (ValueError, RuntimeError, cv2.error, np.linalg.LinAlgError):
                result["drift_check"] = "ANCHOR_ERROR"
            finally:
                self.detection_times.append((time.perf_counter() - detection_start) * 1000)

        # -----------------------------------
        # Accept successful tracking
        # -----------------------------------

        self.tracking_data = updated_data

        self.successful_frames += 1

        self.consecutive_failures = 0

        result.update({

            "initialized": True,

            "tracking_good": True,

            "geometry_valid": True,

            "blur_score": float(blur_score),

            "motion_score": float(motion_score),

            "stable": bool(stable),

            "visible_ratio": float(visible_ratio),

            "rotation_angle":
                geometry_metrics["rotation_angle"],

            "min_cell_size":
                geometry_metrics["min_cell_size"],

            "active_points": len(
                updated_data["prev_points"]
            ),

            "reason": "Tracking Good"
        })

        return self.finalize_result(
            result,
            start
        )

    # ---------------------------------------
    # Tracking failure handling
    # ---------------------------------------

    @staticmethod
    def correct_drift(data, detected):
        if detected is None or any(detected[k] != data[k] for k in ("grid_rows", "grid_columns")):
            return None, None
        predicted = np.asarray(data["corners"], np.float32).reshape(4, 2)
        observed = np.asarray(detected["source_points"], np.float32).reshape(4, 2)
        if not np.isfinite(observed).all() or not cv2.isContourConvex(observed):
            return None, None
        # Cyclic alignment preserves orientation; do not accept reflected ordering.
        if cv2.contourArea(predicted, oriented=True) * cv2.contourArea(observed, oriented=True) <= 0:
            return None, None
        candidates = [np.roll(observed, k, axis=0) for k in range(4)]
        aligned = min(candidates, key=lambda q: float(np.mean(np.linalg.norm(q-predicted, axis=1))))
        errors = np.linalg.norm(aligned-predicted, axis=1)
        drift = float(np.mean(errors))
        edge = float(np.min(np.linalg.norm(predicted-np.roll(predicted, 1, axis=0), axis=1)))
        # Reject large jumps; ordinary loss/recovery remains responsible for reacquisition.
        if edge <= 0 or float(np.max(errors)) > .10 * edge:
            return None, drift
        H = cv2.getPerspectiveTransform(predicted, aligned)
        return update_t2_tracking_geometry(data, H), drift

    def register_failure(
        self,
        result,
        reason,
        start
    ):

        if self.initialized:

            self.failed_frames += 1

            self.consecutive_failures += 1

            if (

                self.consecutive_failures

                >= INTEGRATED_MAX_FAILURES
            ):

                self.initialized = False

                self.tracking_data = None

                self.tracking_losses += 1

                self.recovery_start = (
                    time.perf_counter()
                )

                self.last_detection_frame = (
                    self.total_frames
                    - INTEGRATED_DETECTION_INTERVAL
                )

                self.consecutive_failures = 0

                reason = (
                    f"Tracking Lost: {reason}"
                )

        result["reason"] = reason

        result["initialized"] = self.initialized

        result["geometry_valid"] = False

        return self.finalize_result(
            result,
            start
        )

    # ---------------------------------------
    # Finalize frame result
    # ---------------------------------------

    def finalize_result(self, result, start):

        elapsed = (

            time.perf_counter() - start

        ) * 1000

        self.processing_times.append(elapsed)

        result["processing_ms"] = elapsed

        result["full_detection_count"] = (
            self.full_detection_count
        )

        result["feature_refresh_count"] = (
            self.feature_refresh_count
        )

        self.last_result = result

        return result

    # ---------------------------------------
    # Access current valid geometry
    # ---------------------------------------

    def get_geometry(self):

        if not self.initialized:

            return None

        if (

            self.last_result is None

            or not self.last_result["geometry_valid"]
        ):

            return None

        return {

            key: (
                value.copy()
                if isinstance(value, np.ndarray)
                else value
            )

            for key, value

            in self.tracking_data.items()
        }

def validate_t3_dynamic_geometry(geometry):

    required_keys = [

        "homography_matrix",

        "grid_rows",

        "grid_columns",

        "warp_width",

        "warp_height",

        "row_boundaries",

        "column_boundaries"
    ]

    if geometry is None:

        raise ValueError("Geometry is missing")

    for key in required_keys:

        if key not in geometry:

            raise ValueError(
                f"Missing geometry key: {key}"
            )

    rows = int(geometry["grid_rows"])

    cols = int(geometry["grid_columns"])

    width = int(geometry["warp_width"])

    height = int(geometry["warp_height"])

    if not (8 <= rows <= 16 and rows == cols):

        raise ValueError(
            "Expected a square grid between 8 and 16"
        )

    if width <= 0 or height <= 0:

        raise ValueError("Invalid warp dimensions")

    H = np.asarray(

        geometry["homography_matrix"],

        dtype=np.float64
    )

    if H.shape != (3, 3):

        raise ValueError("Invalid homography shape")

    if not np.isfinite(H).all():

        raise ValueError("Non-finite homography")

    if np.linalg.matrix_rank(H) != 3:

        raise ValueError("Singular homography")

    return rows, cols, width, height, H

def prepare_dynamic_t3_grid(

    frame,

    geometry,

    normalize_lighting=False
):

    rows, cols, width, height, H = (

        validate_t3_dynamic_geometry(geometry)
    )

    if not isinstance(frame, np.ndarray):

        raise ValueError("Invalid frame type")

    if frame.dtype != np.uint8 or frame.size == 0:

        raise ValueError("Invalid frame data")

    if frame.ndim == 3 and frame.shape[2] == 3:

        gray = cv2.cvtColor(

            frame,

            cv2.COLOR_BGR2GRAY
        )

    elif frame.ndim == 2:

        gray = frame

    else:

        raise ValueError("Expected BGR or grayscale")


    # Original T3 boundary validation

    y = _pixel_edges(

        np.asarray(geometry["row_boundaries"]),

        rows,

        height,

        "row"
    )

    x = _pixel_edges(

        np.asarray(geometry["column_boundaries"]),

        cols,

        width,

        "column"
    )


    # Perspective rectification

    warped = cv2.warpPerspective(

        gray,

        H,

        (width, height)
    )


    # Optional T4 illumination normalization

    if normalize_lighting:

        warped = normalize_illumination(warped)

        warped = enhance_local_contrast(warped)


    # Original T3 cell extraction strategy

    cells = np.empty(

        (rows, cols, T3_CELL_SIZE, T3_CELL_SIZE),

        dtype=np.uint8
    )

    for row in range(rows):

        for col in range(cols):

            crop = warped[

                y[row]:y[row + 1],

                x[col]:x[col + 1]
            ]

            method = (

                cv2.INTER_AREA

                if min(crop.shape) >= T3_CELL_SIZE

                else cv2.INTER_CUBIC
            )

            cells[row, col] = cv2.resize(

                crop,

                (T3_CELL_SIZE, T3_CELL_SIZE),

                interpolation=method
            )


    # Reuse original T3 output structure

    grid = T2Grid(

        rows,

        cols,

        cells,

        build_neighbor_map(rows, cols)
    )

    return grid, warped

class T4OrientationAdapter:

    def __init__(self, reader):

        self.reader = reader

        self.reset()


    def reset(self):

        self.correction_degrees = None

        self.grid_shape = None

        self.last_result = None

        self.detection_count = 0

        self.successful_detections = 0

        self.last_detection_ms = None


    def invalidate(self):

        self.correction_degrees = None

        self.grid_shape = None

        self.last_result = None


    def is_resolved(self):

        return self.correction_degrees is not None


    def get_correction(self):

        return self.correction_degrees


    def resolve(self, grid, words, force=False):

        current_shape = (

            grid.rows,

            grid.cols
        )

        if self.grid_shape != current_shape:

            self.invalidate()


        if self.is_resolved() and not force:

            return self.last_result


        self.invalidate()

        start = time.perf_counter()

        result = detect_orientation(

            grid.cell_images,

            words,

            grid.neighbors,

            self.reader.read
        )

        self.last_detection_ms = (

            time.perf_counter() - start

        ) * 1000

        self.detection_count += 1

        self.last_result = result


        if result.winner is not None:

            self.correction_degrees = (

                result.winner.correction_degrees_ccw
            )

            self.grid_shape = current_shape

            self.successful_detections += 1


        return result


    def correct_cell(self, cell):

        if not self.is_resolved():

            raise RuntimeError(

                "Orientation has not been resolved"
            )

        turns = self.correction_degrees // 90

        corrected = np.rot90(cell, turns)

        return np.ascontiguousarray(corrected)

@dataclass
class T4RecognitionResult:

    matrix: np.ndarray

    scores: np.ndarray

    candidates: tuple

    rows: int

    cols: int

    correction_degrees: int

    recognized_cells: int

    unknown_cells: int

    recognition_ratio: float

    mean_score: float

    processing_ms: float

class T4CharacterRecognitionAdapter:

    def __init__(self, reader, orientation_adapter):

        self.reader = reader

        self.orientation_adapter = orientation_adapter

        self.recognition_count = 0


    def recognize(self, grid):

        if not self.orientation_adapter.is_resolved():

            raise RuntimeError(
                "Orientation must be resolved first"
            )


        rows = grid.rows

        cols = grid.cols


        if self.orientation_adapter.grid_shape != (rows, cols):

            raise ValueError(
                "Grid shape does not match cached orientation"
            )


        expected_shape = (

            rows,

            cols,

            T3_CELL_SIZE,

            T3_CELL_SIZE
        )


        if grid.cell_images.shape != expected_shape:

            raise ValueError(
                "Invalid character cell dimensions"
            )


        if grid.cell_images.dtype != np.uint8:

            raise ValueError(
                "Expected uint8 character cells"
            )


        start = time.perf_counter()


        matrix = np.full(

            (rows, cols),

            T3_UNKNOWN_CHARACTER,

            dtype="<U1"
        )


        scores = np.zeros(

            (rows, cols),

            dtype=np.float32
        )


        candidate_rows = []


        for row in range(rows):

            row_candidates = []


            for col in range(cols):

                cell = grid.cell_images[row, col]


                corrected_cell = (

                    self.orientation_adapter.correct_cell(
                        cell
                    )
                )


                ranked = self.reader.read(
                    corrected_cell
                )


                row_candidates.append(ranked)


                if ranked:

                    matrix[row, col] = ranked[0].letter

                    scores[row, col] = ranked[0].score


            candidate_rows.append(
                tuple(row_candidates)
            )


        known_mask = (

            matrix != T3_UNKNOWN_CHARACTER
        )


        recognized_cells = int(

            np.count_nonzero(known_mask)
        )


        unknown_cells = (

            rows * cols - recognized_cells
        )


        recognition_ratio = (

            recognized_cells / (rows * cols)
        )


        mean_score = (

            float(np.mean(scores[known_mask]))

            if recognized_cells > 0

            else 0.0
        )


        processing_ms = (

            time.perf_counter() - start

        ) * 1000


        self.recognition_count += 1


        return T4RecognitionResult(

            matrix=matrix,

            scores=scores,

            candidates=tuple(candidate_rows),

            rows=rows,

            cols=cols,

            correction_degrees=(

                self.orientation_adapter.get_correction()
            ),

            recognized_cells=recognized_cells,

            unknown_cells=unknown_cells,

            recognition_ratio=recognition_ratio,

            mean_score=mean_score,

            processing_ms=processing_ms
        )

def evaluate_recognition_gate(tracking_result, geometry):

    if tracking_result is None:

        return False, "Missing Tracking Result"


    if not tracking_result.get("initialized", False):

        return False, "Tracker Not Initialized"


    if not tracking_result.get("tracking_good", False):

        return False, "Tracking Failure"


    if not tracking_result.get("geometry_valid", False):

        return False, "Invalid Tracking Geometry"


    if geometry is None:

        return False, "Missing Geometry"


    try:

        validate_t3_dynamic_geometry(geometry)

    except (ValueError, TypeError, KeyError, np.linalg.LinAlgError):

        return False, "Invalid Recognition Geometry"


    blur_score = tracking_result.get("blur_score")

    motion_score = tracking_result.get("motion_score")


    if blur_score is None or not np.isfinite(blur_score):

        return False, "Invalid Blur Score"


    if motion_score is None or not np.isfinite(motion_score):

        return False, "Invalid Motion Score"


    if blur_score < MIN_BLUR_SCORE:

        return False, "Motion Blur Detected"


    if motion_score > MAX_STABLE_MOTION:

        return False, "Excessive Motion"


    if not tracking_result.get("stable", False):

        return False, "Unstable Frame"


    return True, "Recognition Allowed"

class T4TemporalRecognitionController:

    def __init__(self):

        self.reset()


    def reset(self):

        self.voter = TemporalVoter()

        self.monitor = MatrixStabilityMonitor()

        self.grid_shape = None

        self.last_frame_id = None

        self.accepted_readings = 0

        self.rejected_readings = 0

        self.consensus_count = 0

        self.last_consensus = None

        self.last_confidence = None


    def update(

        self,

        recognition_result,

        frame_id,

        stable=True
    ):

        output = {

            "accepted": False,

            "consensus_available": False,

            "matrix_stable": False,

            "consensus": None,

            "confidence": None,

            "stable_matrix": None,

            "reason": None
        }


        if not stable:

            self.rejected_readings += 1

            self.monitor.update(None, frame_stable=False)

            output["reason"] = "Unstable Reading"

            return output


        if recognition_result is None:

            self.rejected_readings += 1

            output["reason"] = "Missing Recognition"

            return output


        if (

            self.last_frame_id is not None

            and frame_id <= self.last_frame_id
        ):

            self.rejected_readings += 1

            output["reason"] = "Duplicate or Old Frame"

            return output


        matrix = recognition_result.matrix

        shape = matrix.shape


        if (

            self.grid_shape is not None

            and self.grid_shape != shape
        ):

            self.reset()


        self.grid_shape = shape


        accepted = self.voter.add_matrix(

            matrix,

            stable=True
        )


        if not accepted:

            self.rejected_readings += 1

            output["reason"] = "Invalid Character Matrix"

            return output


        self.last_frame_id = frame_id

        self.accepted_readings += 1

        output["accepted"] = True


        consensus, confidence = self.voter.get_consensus()


        if consensus is None:

            output["reason"] = "Collecting Readings"

            return output


        self.consensus_count += 1

        self.last_consensus = consensus.copy()

        self.last_confidence = confidence.copy()


        self.monitor.update(

            consensus,

            frame_stable=True
        )


        matrix_stable = self.monitor.is_stable()


        output.update({

            "consensus_available": True,

            "matrix_stable": matrix_stable,

            "consensus": consensus.copy(),

            "confidence": confidence.copy(),

            "stable_matrix": (

                self.monitor.get_stable_matrix()

                if matrix_stable

                else None
            ),

            "reason": (

                "Stable Matrix Available"

                if matrix_stable

                else "Waiting for Matrix Stability"
            )
        })


        return output

def is_e_complete_matrix(matrix):

    if not isinstance(matrix, np.ndarray):
        return False

    if matrix.ndim != 2:
        return False

    rows, cols = matrix.shape

    if rows != cols or not 8 <= rows <= 16:
        return False

    return bool(
        np.all(
            np.isin(
                matrix,
                list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
            )
        )
    )

def compare_e_matrices(reference, current):

    result = {
        "valid": False,
        "shape_changed": False,
        "changed_cells": 0,
        "change_ratio": None
    }

    if not is_e_complete_matrix(reference):
        return result

    if not is_e_complete_matrix(current):
        return result

    result["valid"] = True

    if reference.shape != current.shape:

        result["shape_changed"] = True

        return result

    changed_cells = int(
        np.count_nonzero(reference != current)
    )

    result["changed_cells"] = changed_cells

    result["change_ratio"] = (
        changed_cells / reference.size
    )

    return result

class T4PuzzleReplacementMonitor:

    def __init__(self):

        self.reset()

    def reset(self):

        self.reference = None

        self.candidate = None

        self.confirmation_count = 0

        self.last_frame_id = None

    def set_reference(self, matrix):

        if not is_e_complete_matrix(matrix):
            raise ValueError("Invalid reference matrix")

        self.reference = matrix.copy()

        self.candidate = None

        self.confirmation_count = 0

    def clear_candidate(self):

        self.candidate = None

        self.confirmation_count = 0

    def update(self, matrix, frame_id, stable=True):

        result = {
            "candidate_detected": False,
            "new_puzzle": False,
            "confirmation_count": 0,
            "change_ratio": None,
            "shape_changed": False,
            "reason": None
        }

        if (
            self.last_frame_id is not None
            and frame_id <= self.last_frame_id
        ):

            result["reason"] = "Duplicate or Old Frame"

            return result

        self.last_frame_id = frame_id

        if not stable:

            self.clear_candidate()

            result["reason"] = "Unstable Observation"

            return result

        if not is_e_complete_matrix(matrix):

            self.clear_candidate()

            result["reason"] = "Incomplete Matrix"

            return result

        if self.reference is None:

            result["reason"] = "No Reference Puzzle"

            return result

        comparison = compare_e_matrices(
            self.reference,
            matrix
        )

        ratio = comparison["change_ratio"]

        shape_changed = comparison["shape_changed"]

        result["change_ratio"] = ratio

        result["shape_changed"] = shape_changed

        replacement_candidate = (
            shape_changed
            or (
                ratio is not None
                and ratio >= E_NEW_PUZZLE_CHANGE_RATIO
            )
        )

        if not replacement_candidate:

            self.clear_candidate()

            result["reason"] = "Same Puzzle"

            return result

        result["candidate_detected"] = True

        if (
            self.candidate is not None
            and np.array_equal(self.candidate, matrix)
        ):

            self.confirmation_count += 1

        else:

            self.candidate = matrix.copy()

            self.confirmation_count = 1

        result["confirmation_count"] = (
            self.confirmation_count
        )

        result["new_puzzle"] = (
            self.confirmation_count
            >= E_NEW_PUZZLE_CONFIRMATIONS
        )

        result["reason"] = (
            "New Puzzle Confirmed"
            if result["new_puzzle"]
            else "Confirming New Puzzle"
        )

        return result

class T4PuzzleSessionManager:

    def __init__(self, temporal_controller, orientation_adapter):

        self.temporal_controller = temporal_controller

        self.orientation_adapter = orientation_adapter

        self.session_id = 0

        self.active = False

        self.last_reason = "Not Started"

        self.last_accepted_frame_id = None

        self.session_history = []

    def invalidate_orientation(self):

        # Reuse the existing adapter's cache fields.

        self.orientation_adapter.correction_degrees = None

        self.orientation_adapter.grid_shape = None

    def start_session(self, reason="Initial Puzzle"):

        self.session_id += 1

        self.active = True

        self.last_reason = reason

        self.last_accepted_frame_id = None

        self.temporal_controller.reset()

        self.invalidate_orientation()

        self.session_history.append({
            "session_id": self.session_id,
            "reason": reason
        })

        return self.session_id

    def invalidate_session(self, reason="Tracking Lost"):

        self.active = False

        self.last_reason = reason

        self.last_accepted_frame_id = None

        self.temporal_controller.reset()

        self.invalidate_orientation()

    def accepts_result(self, session_id, frame_id):

        if not self.active:
            return False

        if session_id != self.session_id:
            return False

        if (
            self.last_accepted_frame_id is not None
            and frame_id <= self.last_accepted_frame_id
        ):
            return False

        return True

    def mark_result_accepted(self, session_id, frame_id):

        if not self.accepts_result(session_id, frame_id):
            return False

        self.last_accepted_frame_id = frame_id

        return True

class T4MatrixChangeController:

    def __init__(self, temporal_controller, orientation_adapter):

        self.session = T4PuzzleSessionManager(
            temporal_controller,
            orientation_adapter
        )

        self.detector = MatrixChangeDetector()

        self.replacement = T4PuzzleReplacementMonitor()

        self.pending_matrix = None

        self.pending_request_id = None

        self.request_counter = 0

        self.last_frame_id = None

        self.search_requests = 0

        self.completed_searches = 0

        self.skipped_searches = 0

        self.new_puzzle_count = 0

        self.session.start_session()

    def clear_pending(self):

        self.pending_matrix = None

        self.pending_request_id = None

    def start_fresh_session(self, reason):

        self.clear_pending()

        self.detector = MatrixChangeDetector()

        self.replacement.reset()

        self.last_frame_id = None

        return self.session.start_session(reason)

    def handle_tracking_loss(self):

        self.clear_pending()

        self.detector = MatrixChangeDetector()

        self.replacement.reset()

        self.last_frame_id = None

        self.session.invalidate_session(
            "Tracking Lost"
        )

    def handle_tracking_recovery(self):

        return self.start_fresh_session(
            "Tracking Recovered"
        )

    def update(
        self,
        matrix,
        frame_id,
        session_id,
        stable=True
    ):

        output = {
            "should_search": False,
            "new_puzzle": False,
            "session_id": self.session.session_id,
            "request_id": None,
            "matrix": None,
            "reason": None
        }

        if not self.session.accepts_result(
            session_id,
            frame_id
        ):

            output["reason"] = "Stale or Duplicate Result"

            return output

        self.session.mark_result_accepted(
            session_id,
            frame_id
        )

        if not stable:

            self.replacement.clear_candidate()

            self.skipped_searches += 1

            output["reason"] = "Unstable Matrix"

            return output

        if not is_e_complete_matrix(matrix):

            self.replacement.clear_candidate()

            self.skipped_searches += 1

            output["reason"] = "Incomplete Matrix"

            return output

        if self.replacement.reference is not None:

            replacement_result = self.replacement.update(
                matrix,
                frame_id,
                stable=True
            )

            if replacement_result["new_puzzle"]:

                self.new_puzzle_count += 1

                new_session_id = self.start_fresh_session(
                    "New Puzzle Confirmed"
                )

                output["new_puzzle"] = True

                output["session_id"] = new_session_id

                output["reason"] = (
                    "New Puzzle - Fresh Readings Required"
                )

                return output

            if replacement_result["candidate_detected"]:

                self.skipped_searches += 1

                output["reason"] = "Confirming New Puzzle"

                return output

        if self.pending_matrix is not None:

            self.skipped_searches += 1

            output["reason"] = "Search Already Pending"

            return output

        decision = self.detector.evaluate(
            matrix,
            stable=True
        )

        if not decision["should_search"]:

            self.skipped_searches += 1

            output["reason"] = decision["reason"]

            return output

        self.request_counter += 1

        self.pending_request_id = self.request_counter

        self.pending_matrix = matrix.copy()

        self.search_requests += 1

        output.update({
            "should_search": True,
            "request_id": self.pending_request_id,
            "matrix": self.pending_matrix.copy(),
            "reason": decision["reason"]
        })

        return output

    def complete_search(
        self,
        session_id,
        request_id,
        success
    ):

        if not self.session.active:
            return False

        if session_id != self.session.session_id:
            return False

        if request_id != self.pending_request_id:
            return False

        if self.pending_matrix is None:
            return False

        if success:

            self.detector.mark_solved(
                self.pending_matrix
            )

            self.replacement.set_reference(
                self.pending_matrix
            )

            self.completed_searches += 1

        self.clear_pending()

        return True

class T4WordSearchAdapter:

    def __init__(self):

        self.search_count = 0
        self.neighbor_cache = {}

    def get_neighbors(self, rows, cols):

        key = (rows, cols)

        if key not in self.neighbor_cache:

            self.neighbor_cache[key] = build_neighbor_map(
                rows, cols
            )

        return self.neighbor_cache[key]

    def search(self, matrix, words, stable=True):

        if not stable:
            raise ValueError("Unstable matrix")

        if not validate_search_matrix(matrix):
            raise ValueError("Invalid or incomplete matrix")

        matrix = np.asarray(matrix).copy()

        rows, cols = matrix.shape

        start = perf_counter()

        neighbors = self.get_neighbors(rows, cols)

        original_results = search_exact(
            matrix.tolist(),
            words,
            neighbors
        )

        results = []

        for result in original_results:

            matches = []

            for match in result.matches:

                cells = [
                    [int(row), int(col)]
                    for row, col in match.cells
                ]

                matches.append({
                    "cells": cells,
                    "start": cells[0],
                    "end": cells[-1]
                })

            results.append({
                "word": result.word,
                "found": bool(result.found),
                "status": (
                    "exact"
                    if result.found
                    else "not_found"
                ),
                "matches": matches
            })

        elapsed_ms = (perf_counter() - start) * 1000

        self.search_count += 1

        found_count = sum(
            item["found"] for item in results
        )

        return {
            "rows": rows,
            "cols": cols,
            "matrix": matrix.copy(),
            "total_words": len(results),
            "found_words": found_count,
            "missing_words": len(results) - found_count,
            "results": results,
            "processing_ms": elapsed_ms
        }

def validate_search_matrix(matrix):

    if matrix is None:
        return False

    matrix = np.asarray(matrix)

    if matrix.ndim != 2:
        return False

    rows, cols = matrix.shape

    if rows != cols or not 8 <= rows <= 16:
        return False

    return bool(
        np.isin(
            matrix,
            list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        ).all()
    )

class T4SolutionCache:

    def __init__(self):

        self.key = None
        self.solution = None

        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(matrix, words):

        matrix = np.asarray(matrix, dtype="U1")

        normalized_words = tuple(
            dict.fromkeys(
                word.strip().upper()
                for word in words
                if word.strip()
            )
        )

        return (
            matrix.shape,
            tuple(matrix.ravel().tolist()),
            normalized_words
        )

    def get(self, matrix, words):

        if not validate_search_matrix(matrix):
            self.misses += 1
            return None

        key = self.make_key(matrix, words)

        if self.key == key and self.solution is not None:

            self.hits += 1

            return copy.deepcopy(self.solution)

        self.misses += 1
        return None

    def store(self, matrix, words, solution):

        if not validate_search_matrix(matrix):
            raise ValueError("Cannot cache invalid matrix")

        if not np.array_equal(
            matrix,
            solution["matrix"]
        ):
            raise ValueError("Solution matrix mismatch")

        self.key = self.make_key(matrix, words)

        self.solution = copy.deepcopy(solution)

    def invalidate(self):

        self.key = None
        self.solution = None

class T4ConditionalWordSearch:

    def __init__(self, words):

        self.words = tuple(words)

        self.adapter = T4WordSearchAdapter()
        self.cache = T4SolutionCache()

        self.active_session = None
        self.last_frame_id = -1

        self.current_solution = None

        self.search_requests = 0
        self.executed_searches = 0
        self.reused_solutions = 0
        self.rejected_results = 0
        self.skipped_searches = 0
        self.failed_searches = 0

    def start_session(self, session_id):

        self.active_session = session_id
        self.last_frame_id = -1
        self.current_solution = None

    def tracking_lost(self):

        self.active_session = None
        self.current_solution = None
        self.last_frame_id = -1

        # Keep the cache for verified same-puzzle recovery.

    def process(
        self,
        matrix,
        stable,
        should_search,
        session_id,
        frame_id
    ):

        def response(status, solution=None, success=False):

            return {
                "status": status,
                "solution": copy.deepcopy(solution),
                "search_success": success,
                "session_id": session_id,
                "frame_id": frame_id
            }

        if (
            self.active_session is None
            or session_id != self.active_session
        ):

            self.rejected_results += 1

            return response("STALE_SESSION")

        if frame_id <= self.last_frame_id:

            self.rejected_results += 1

            return response("DUPLICATE_FRAME")

        self.last_frame_id = frame_id

        if not stable:

            self.rejected_results += 1

            return response("UNSTABLE_MATRIX")

        if not validate_search_matrix(matrix):

            self.rejected_results += 1

            return response("INCOMPLETE_MATRIX")

        if not should_search:

            self.skipped_searches += 1

            valid_solution = self.current_solution

            if valid_solution is not None:

                if not np.array_equal(
                    valid_solution["matrix"],
                    matrix
                ):
                    valid_solution = None

            return response(
                "SEARCH_SKIPPED",
                valid_solution
            )

        self.search_requests += 1

        cached = self.cache.get(matrix, self.words)

        if cached is not None:

            self.reused_solutions += 1
            self.current_solution = cached

            return response(
                "CACHE_REUSED",
                cached,
                True
            )

        try:

            solution = self.adapter.search(
                matrix,
                self.words,
                stable=True
            )

            self.cache.store(
                matrix,
                self.words,
                solution
            )

            self.current_solution = solution
            self.executed_searches += 1

            return response(
                "SEARCH_COMPLETED",
                solution,
                True
            )

        except Exception as error:

            self.failed_searches += 1
            self.current_solution = None

            result = response("SEARCH_FAILED")
            result["error"] = str(error)

            return result

def create_recognition_job(
    frame,
    geometry,
    session_id,
    generation_id,
    frame_id,
    normalize_lighting=False
):

    validate_t3_dynamic_geometry(geometry)

    return T4RecognitionJob(
        session_id=session_id,
        generation_id=generation_id,
        frame_id=frame_id,

        frame=frame.copy(),
        geometry=copy.deepcopy(geometry),

        submitted_at=perf_counter(),

        normalize_lighting=normalize_lighting
    )

@dataclass
class T4RecognitionJob:

    session_id: int
    generation_id: int
    frame_id: int

    frame: np.ndarray
    geometry: dict

    submitted_at: float

    normalize_lighting: bool = False

@dataclass
class T4AsyncRecognitionResult:

    session_id: int
    generation_id: int
    frame_id: int

    success: bool
    recognition: object

    submitted_at: float
    completed_at: float

    extraction_ms: float
    orientation_ms: float
    recognition_ms: float
    total_ms: float

    error: str = ""

class T4BackgroundRecognitionWorker:

    def __init__(self, words):

        self.words = tuple(words)

        self.reader = LetterReader(
            t3_template_bank.copy(),
            threshold=T3_RECOGNITION_THRESHOLD,
            method=T3_RECOGNITION_METHOD
        )

        self.orientation = T4OrientationAdapter(
            self.reader
        )

        self.recognizer = T4CharacterRecognitionAdapter(
            self.reader,
            self.orientation
        )

        self.active_identity = None

    def execute(self, job):

        start = perf_counter()

        extraction_ms = 0.0
        orientation_ms = 0.0
        recognition_ms = 0.0

        try:

            identity = (
                job.session_id,
                job.generation_id
            )

            if identity != self.active_identity:

                self.orientation.invalidate()
                self.active_identity = identity

            extraction_start = perf_counter()

            grid, warped = prepare_dynamic_t3_grid(
                job.frame,
                job.geometry,
                normalize_lighting=job.normalize_lighting
            )

            extraction_ms = (
                perf_counter() - extraction_start
            ) * 1000

            orientation_start = perf_counter()

            self.orientation.resolve(
                grid,
                self.words
            )

            orientation_ms = (
                perf_counter() - orientation_start
            ) * 1000

            recognition_start = perf_counter()

            recognition = self.recognizer.recognize(grid)

            recognition_ms = (
                perf_counter() - recognition_start
            ) * 1000

            completed = perf_counter()

            return T4AsyncRecognitionResult(
                session_id=job.session_id,
                generation_id=job.generation_id,
                frame_id=job.frame_id,

                success=True,
                recognition=recognition,

                submitted_at=job.submitted_at,
                completed_at=completed,

                extraction_ms=extraction_ms,
                orientation_ms=orientation_ms,
                recognition_ms=recognition_ms,

                total_ms=(completed - start) * 1000
            )

        except Exception as error:

            completed = perf_counter()

            return T4AsyncRecognitionResult(
                session_id=job.session_id,
                generation_id=job.generation_id,
                frame_id=job.frame_id,

                success=False,
                recognition=None,

                submitted_at=job.submitted_at,
                completed_at=completed,

                extraction_ms=extraction_ms,
                orientation_ms=orientation_ms,
                recognition_ms=recognition_ms,

                total_ms=(completed - start) * 1000,

                error=str(error)
            )

class T4AsyncRecognitionController:

    def __init__(
        self,
        words,
        min_interval=G_MIN_READ_INTERVAL,
        max_age_ms=G_MAX_RESULT_AGE_MS,
        worker=None
    ):

        self.worker = (
            worker
            if worker is not None
            else T4BackgroundRecognitionWorker(words)
        )

        self.executor = ThreadPoolExecutor(
            max_workers=G_MAX_WORKERS
        )

        self.future = None

        self.active_session = None
        self.generation_id = 0

        self.last_submitted_frame = -1
        self.last_accepted_frame = -1

        self.min_interval = min_interval
        self.max_age_ms = max_age_ms

        self.closed = False

        self.stats = {
            "submission_attempts": 0,
            "submitted_jobs": 0,
            "busy_skips": 0,
            "interval_skips": 0,
            "gate_rejections": 0,
            "inactive_rejections": 0,
            "completed_jobs": 0,
            "accepted_results": 0,
            "stale_results": 0,
            "expired_results": 0,
            "failed_results": 0,
            "unstable_result_rejections": 0,
            "cancelled_jobs": 0,
            "maximum_pending_jobs": 0
        }

        self.worker_times = []
        self.result_ages = []
        self.submission_times = []

    def start_session(self, session_id):

        self.invalidate()

        self.active_session = session_id

        self.last_submitted_frame = -1
        self.last_accepted_frame = -1

    def invalidate(self):

        self.generation_id += 1

        if self.future is not None:

            if self.future.cancel():

                self.stats["cancelled_jobs"] += 1
                self.future = None

    def tracking_lost(self):

        self.invalidate()

        self.active_session = None

        self.last_submitted_frame = -1
        self.last_accepted_frame = -1

    def is_busy(self):

        return self.future is not None

    def submit(
        self,
        frame,
        geometry,
        tracking_result,
        frame_id,
        normalize_lighting=False
    ):

        start = perf_counter()

        self.stats["submission_attempts"] += 1

        if self.closed or self.active_session is None:

            self.stats["inactive_rejections"] += 1

            return False, "INACTIVE_SESSION"

        allowed, reason = evaluate_recognition_gate(
            tracking_result,
            geometry
        )

        if not allowed:

            self.stats["gate_rejections"] += 1

            return False, reason

        if self.future is not None:

            self.stats["busy_skips"] += 1

            return False, "WORKER_BUSY"

        if (
            self.last_submitted_frame >= 0
            and (
                frame_id <= self.last_submitted_frame
                or frame_id - self.last_submitted_frame
                < self.min_interval
            )
        ):

            self.stats["interval_skips"] += 1

            return False, "READ_INTERVAL"

        job = create_recognition_job(
            frame,
            geometry,
            session_id=self.active_session,
            generation_id=self.generation_id,
            frame_id=frame_id,
            normalize_lighting=normalize_lighting
        )

        self.future = self.executor.submit(
            self.worker.execute,
            job
        )

        self.last_submitted_frame = frame_id

        self.stats["submitted_jobs"] += 1

        self.stats["maximum_pending_jobs"] = max(
            self.stats["maximum_pending_jobs"],
            1
        )

        self.submission_times.append(
            (perf_counter() - start) * 1000
        )

        return True, "JOB_SUBMITTED"

    def poll(self, current_stable=True):

        if self.future is None:

            return None, "NO_PENDING_JOB"

        if not self.future.done():

            return None, "WORKER_BUSY"

        future = self.future
        self.future = None

        self.stats["completed_jobs"] += 1

        try:

            result = future.result()

        except Exception:

            self.stats["failed_results"] += 1

            return None, "WORKER_EXCEPTION"

        if (
            self.active_session is None
            or result.session_id != self.active_session
            or result.generation_id != self.generation_id
            or result.frame_id <= self.last_accepted_frame
        ):

            self.stats["stale_results"] += 1

            return None, "STALE_RESULT"

        if not result.success:

            self.stats["failed_results"] += 1

            return None, "RECOGNITION_FAILED"

        age_ms = (
            perf_counter() - result.submitted_at
        ) * 1000

        if age_ms > self.max_age_ms:

            self.stats["expired_results"] += 1

            return None, "EXPIRED_RESULT"

        if not current_stable:

            self.stats["unstable_result_rejections"] += 1

            return None, "CURRENT_FRAME_UNSTABLE"

        self.last_accepted_frame = result.frame_id

        self.stats["accepted_results"] += 1

        self.worker_times.append(result.total_ms)
        self.result_ages.append(age_ms)

        return result, "RESULT_ACCEPTED"

    def get_statistics(self):

        result = self.stats.copy()

        result["median_worker_ms"] = (
            float(np.median(self.worker_times))
            if self.worker_times else None
        )

        result["median_result_age_ms"] = (
            float(np.median(self.result_ages))
            if self.result_ages else None
        )

        result["median_submission_ms"] = (
            float(np.median(self.submission_times))
            if self.submission_times else None
        )

        return result

    def close(self):

        if not self.closed:

            self.tracking_lost()

            self.executor.shutdown(
                wait=True,
                cancel_futures=True
            )

            self.future = None
            self.closed = True

    def __enter__(self):

        return self

    def __exit__(self, exc_type, exc_value, traceback):

        self.close()

@dataclass
class T4IntegratedOutput:
    frame_id: int
    session_id: int
    tracking_good: bool = False
    geometry_valid: bool = False
    frame_stable: bool = False
    recognition_submitted: bool = False
    recognition_accepted: bool = False
    consensus_available: bool = False
    matrix_stable: bool = False
    new_puzzle: bool = False
    geometry: object = None
    matrix: object = None
    confidence: object = None
    solution: object = None
    solution_valid: bool = False
    full_detection: bool = False
    occlusion_ratio: float = 0.0
    recognition_status: str = 'NOT_STARTED'
    search_status: str = 'NOT_STARTED'
    processing_ms: float = 0.0
    reason: str = ''
    reading_matrix: object = None
    periodic_anchor_check: bool = False
    vote_count: int = 0
    consensus_known_cells: int | None = None
    stability_count: int = 0
    vote_resume: str = "NONE"

class T4IntegratedRuntime:

    _retention_started_at = None

    def __init__(self, words=H_WORDS):

        self.words = tuple(words)

        self.tracker = IntegratedT2T4Tracker()

        self.temporal = T4TemporalRecognitionController()

        self.orientation = T4OrientationAdapter(
            t3_letter_reader
        )

        self.change = T4MatrixChangeController(
            self.temporal,
            self.orientation
        )

        self.search = T4ConditionalWordSearch(
            self.words
        )

        self.async_reader = T4AsyncRecognitionController(
            self.words
        )

        self.frame_id = 0

        self.active = False

        self.solution = None
        self.stable_matrix = None
        self.confidence = None

        self.pending_visibility = None

        self.last_output = None

        self.was_stable = False

        self.closed = False

        self.stats = {
            "total_frames": 0,
            "valid_geometry_frames": 0,
            "stable_frames": 0,
            "recognition_submissions": 0,
            "accepted_readings": 0,
            "consensus_results": 0,
            "stable_matrices": 0,
            "new_puzzles": 0,
            "session_starts": 0,
            "session_losses": 0,
            "search_requests": 0,
            "successful_searches": 0,
            "failed_searches": 0,
            "occlusion_protected_readings": 0,
            "illumination_submissions": 0
        }

        self.processing_times = []

    @property
    def session_id(self):

        return self.change.session.session_id

    def clear_output(self):

        self._retention_started_at = None

        self.solution = None
        self.stable_matrix = None
        self.confidence = None

    def synchronize_session(self):

        self.async_reader.start_session(
            self.session_id
        )

        self.search.start_session(
            self.session_id
        )

        self.pending_visibility = None

        self.clear_output()

        self.active = True

        self.stats["session_starts"] += 1

    def start_session(self):

        if not self.change.session.active:

            self.change.handle_tracking_recovery()

        self.synchronize_session()

    def handle_tracking_loss(self):

        if not self.active:
            return

        self.change.handle_tracking_loss()

        self.async_reader.tracking_lost()

        self.search.tracking_lost()

        self.pending_visibility = None

        self.clear_output()

        self.was_stable = False

        self.active = False

        self.stats["session_losses"] += 1

    def handle_instability(self, preserve_votes=False):

        if self.was_stable:

            self.async_reader.invalidate()
            if preserve_votes:
                # The candidate still needs consecutive fresh consensus confirmations.
                self.temporal.monitor.invalidate_candidate()
            else:
                self.temporal.reset()
            self.change.replacement.clear_candidate()

            self.pending_visibility = None

        self.was_stable = False

    def process_recognition(
        self,
        recognition,
        frame_id,
        session_id,
        output,
        cell_visibility=None
    ):

        if not self.active:
            return

        if not self.change.session.accepts_result(
            session_id,
            frame_id
        ):
            return

        if cell_visibility is not None:

            protected_matrix = protect_occluded_cells(
                recognition.matrix,
                cell_visibility
            )

            if np.any(
                protected_matrix != recognition.matrix
            ):

                self.stats[
                    "occlusion_protected_readings"
                ] += 1

            known = int(
                np.count_nonzero(
                    protected_matrix != "?"
                )
            )

            recognition = replace(
                recognition,
                matrix=protected_matrix,
                recognized_cells=known,
                unknown_cells=protected_matrix.size - known,
                recognition_ratio=known / protected_matrix.size
            )

        temporal = self.temporal.update(
            recognition,
            frame_id=frame_id,
            stable=True
        )

        if not temporal["accepted"]:
            return

        output.recognition_accepted = True
        output.reading_matrix = recognition.matrix.copy()
        output.vote_count = self.temporal.voter.get_frame_count()
        output.stability_count = self.temporal.monitor.stable_count
        if temporal["consensus"] is not None:
            output.consensus_known_cells = int(np.count_nonzero(temporal["consensus"] != "?"))

        self.stats["accepted_readings"] += 1

        output.consensus_available = (
            temporal["consensus_available"]
        )

        if temporal["consensus_available"]:

            self.stats["consensus_results"] += 1

            output.confidence = temporal["confidence"]

        matrix = temporal["stable_matrix"]

        matrix_is_current = (
            temporal["matrix_stable"]
            and matrix is not None
            and temporal["consensus"] is not None
            and np.array_equal(
                matrix,
                temporal["consensus"]
            )
        )

        output.matrix_stable = matrix_is_current

        if not matrix_is_current:

            self.change.replacement.clear_candidate()

            consensus = temporal["consensus"]
            raw = recognition.matrix
            previous = self.stable_matrix
            retain = False
            if (
                self.active and self.solution is not None
                and previous is not None and consensus is not None
                and consensus.shape == previous.shape
                and raw.shape == previous.shape
                and output.geometry_valid and output.tracking_good
                and output.frame_stable
            ):
                retain = (
                    np.mean(consensus == previous) >= 0.98
                    and np.mean(raw == previous) >= 0.98
                )
            now = perf_counter()
            if retain:
                if self._retention_started_at is None:
                    self._retention_started_at = now
                if now - self._retention_started_at <= 0.5:
                    output.search_status = "RETAINED_VERIFIED_SOLUTION"
                    return

            self.clear_output()
            output.search_status = "WAITING_FOR_STABILITY"
            return

        self._retention_started_at = None
        self.stats["stable_matrices"] += 1

        self.process_stable_matrix(
            matrix,
            frame_id,
            session_id,
            output
        )

        if not output.new_puzzle:

            self.confidence = (
                temporal["confidence"].copy()
            )

    def process_stable_matrix(
        self,
        matrix,
        frame_id,
        session_id,
        output
    ):

        decision = self.change.update(
            matrix=matrix,
            frame_id=frame_id,
            session_id=session_id,
            stable=True
        )

        output.reason = decision["reason"]

        if decision["new_puzzle"]:

            self.stats["new_puzzles"] += 1

            self.synchronize_session()

            output.session_id = self.session_id

            output.new_puzzle = True

            output.matrix_stable = False

            output.consensus_available = False

            output.confidence = None

            output.search_status = "NEW_PUZZLE"

            return

        if decision["reason"] == "Confirming New Puzzle":

            self.clear_output()

            output.search_status = "CONFIRMING_NEW_PUZZLE"

            return

        if decision["reason"] == "Stale or Duplicate Result":

            output.search_status = "STALE_RESULT"

            return

        if not is_e_complete_matrix(matrix):

            self.clear_output()

            output.search_status = "INCOMPLETE_MATRIX"

            return

        if decision["should_search"]:

            self.stats["search_requests"] += 1

        result = self.search.process(
            matrix=matrix,
            stable=True,
            should_search=decision["should_search"],
            session_id=session_id,
            frame_id=frame_id
        )

        output.search_status = result["status"]

        if decision["should_search"]:

            success = result["search_success"]

            self.change.complete_search(
                session_id=session_id,
                request_id=decision["request_id"],
                success=success
            )

            if success:

                self.stats["successful_searches"] += 1

            else:

                self.stats["failed_searches"] += 1

        if result["solution"] is not None:

            self.solution = result["solution"]

            self.stable_matrix = matrix.copy()

        else:

            self.clear_output()

    def update(
        self,
        frame,
        occlusion_mask=None,
        normalize_lighting=False
    ):

        start = perf_counter()

        self.frame_id += 1

        self.stats["total_frames"] += 1

        output = T4IntegratedOutput(
            frame_id=self.frame_id,
            session_id=self.session_id
        )

        tracking = self.tracker.update(frame)

        geometry = self.tracker.get_geometry()

        output.tracking_good = tracking["tracking_good"]

        output.geometry_valid = tracking["geometry_valid"]

        output.full_detection = tracking["full_detection"]

        output.periodic_anchor_check = tracking.get("drift_check", "NOT_DUE") != "NOT_DUE"
        output.geometry = geometry

        output.reason = tracking["reason"]

        if not output.geometry_valid:

            self.handle_tracking_loss()

            self.async_reader.poll(
                current_stable=False
            )

            return self.finalize(output, start)

        self.stats["valid_geometry_frames"] += 1

        if not self.active:

            self.start_session()

        output.session_id = self.session_id

        allowed, reason = evaluate_recognition_gate(
            tracking,
            geometry
        )

        visibility = None

        if occlusion_mask is not None:

            visibility = h_calculate_cell_visibility(
                occlusion_mask,
                geometry
            )

            output.occlusion_ratio = float(
                np.mean(1.0 - visibility)
            )

            if output.occlusion_ratio > H_MAX_OCCLUSION:

                allowed = False

                reason = "Excessive Occlusion"

        output.frame_stable = allowed

        if not allowed:

            self.handle_instability()

            self.async_reader.poll(
                current_stable=False
            )

            output.recognition_status = reason

            return self.finalize(output, start)

        self.was_stable = True

        self.stats["stable_frames"] += 1

        result, status = self.async_reader.poll(
            current_stable=True
        )

        output.recognition_status = status

        if result is not None:

            snapshot_visibility = (
                self.pending_visibility
            )

            self.pending_visibility = None

            self.process_recognition(
                result.recognition,
                result.frame_id,
                result.session_id,
                output,
                cell_visibility=snapshot_visibility
            )

        if not self.async_reader.is_busy():

            self.pending_visibility = None

        submitted, status = self.async_reader.submit(
            frame,
            geometry,
            tracking,
            frame_id=self.frame_id,
            normalize_lighting=normalize_lighting
        )

        output.recognition_submitted = submitted

        if submitted:

            self.pending_visibility = (
                visibility.copy()
                if visibility is not None
                else None
            )

            self.stats["recognition_submissions"] += 1

            if normalize_lighting:

                self.stats["illumination_submissions"] += 1

        if not output.recognition_accepted:

            output.recognition_status = status

        return self.finalize(output, start)

    def finalize(self, output, start):

        if (self._retention_started_at is not None
                and perf_counter() - self._retention_started_at > 0.5):
            self.clear_output()
            if hasattr(self, "state_controller"):
                self.state_controller.finish_frame(solution_valid=False, stable=output.frame_stable)

        output.session_id = self.session_id

        if (
            self.active
            and output.geometry_valid
            and output.frame_stable
            and self.solution is not None
            and self.stable_matrix is not None
        ):

            output.solution = copy.deepcopy(
                self.solution
            )

            output.matrix = self.stable_matrix.copy()

            output.solution_valid = True

            if self.confidence is not None:

                output.confidence = self.confidence.copy()

        output.processing_ms = (
            perf_counter() - start
        ) * 1000

        self.processing_times.append(
            output.processing_ms
        )

        self.last_output = output

        return output

    def get_statistics(self):

        return {
            **self.stats,

            "actual_word_searches":
                self.search.executed_searches,

            "cached_solutions":
                self.search.reused_solutions,

            "skipped_searches":
                self.search.skipped_searches,

            "full_detection_count":
                self.tracker.full_detection_count,

            "full_detection_rate": (
                self.tracker.full_detection_count
                / max(1, self.stats["total_frames"])
            ),

            "median_processing_ms": (
                float(np.median(self.processing_times))
                if self.processing_times else None
            ),

            "asynchronous":
                self.async_reader.get_statistics()
        }

    def close(self):

        if not self.closed:

            self.handle_tracking_loss()

            self.async_reader.close()

            self.closed = True

    def __enter__(self):

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback
    ):

        self.close()

def h_calculate_cell_visibility(
    occlusion_mask,
    geometry
):

    rows, cols, width, height, H = (
        validate_t3_dynamic_geometry(geometry)
    )

    mask = np.asarray(occlusion_mask)

    if mask.ndim != 2:

        raise ValueError(
            "Occlusion mask must be two-dimensional"
        )

    if mask.shape != (height, width):

        raise ValueError(
            "Expected rectified-grid occlusion mask"
        )

    row_edges = _pixel_edges(
        np.asarray(geometry["row_boundaries"]),
        rows,
        height,
        "row"
    )

    col_edges = _pixel_edges(
        np.asarray(geometry["column_boundaries"]),
        cols,
        width,
        "column"
    )

    visibility = np.ones(
        (rows, cols),
        dtype=np.float32
    )

    for row in range(rows):

        for col in range(cols):

            cell_mask = mask[
                row_edges[row]:row_edges[row + 1],
                col_edges[col]:col_edges[col + 1]
            ]

            if cell_mask.size == 0:

                visibility[row, col] = 0.0

            else:

                visibility[row, col] = float(
                    np.mean(cell_mask == 0)
                )

    return visibility

class T4IntegratedStateController:

    def __init__(self):

        self.machine = StateMachine()

        self.stable_frames = 0
        self.failed_frames = 0

        self.transition_history = []

        self.frame_id = 0

    @property
    def state(self):

        return self.machine.get_state()

    def transition(self, target, reason):

        previous = self.state

        if previous == target:
            return True

        success = self.machine.transition(target)

        if not success:
            raise RuntimeError(
                f"Invalid transition: "
                f"{previous.name} -> {target.name}"
            )

        self.transition_history.append({

            "frame_id": self.frame_id,

            "from_state": previous.name,

            "to_state": target.name,

            "reason": reason
        })

        self.stable_frames = 0
        self.failed_frames = 0

        return True

    def begin_frame(
        self,
        geometry_valid,
        tracking_good,
        stable,
        tracker_initialized
    ):

        self.frame_id += 1

        if self.state == TrackingState.LOST:

            self.transition(
                TrackingState.SEARCH,
                "Recovery Started"
            )

        if self.state == TrackingState.SEARCH:

            if geometry_valid:

                self.transition(
                    TrackingState.LOCK,
                    "Puzzle Detected"
                )

            return self.state

        if not geometry_valid or not tracking_good:

            self.failed_frames += 1

            self.stable_frames = 0

            if (
                self.failed_frames
                >= SM_MAX_TRACKING_FAILURES
                or not tracker_initialized
            ):

                self.transition(
                    TrackingState.LOST,
                    "Tracking Lost"
                )

            return self.state

        self.failed_frames = 0

        if self.state == TrackingState.LOCK:

            if stable:

                self.stable_frames += 1

            else:

                self.stable_frames = 0

            if (
                self.stable_frames
                >= SM_LOCK_STABLE_FRAMES
            ):

                self.transition(
                    TrackingState.READ,
                    "Stable Tracking Confirmed"
                )

        return self.state

    def finish_frame(
        self,
        solution_valid=False,
        new_puzzle=False,
        matrix_changed=False,
        stable=False
    ):

        if self.state == TrackingState.TRACK:

            if (
                new_puzzle
                or matrix_changed
                or not solution_valid
            ):

                self.transition(
                    TrackingState.READ,
                    "Fresh Stable Reading Required"
                )

                return self.state

        if self.state == TrackingState.READ:

            if (
                solution_valid
                and stable
                and not new_puzzle
            ):

                self.transition(
                    TrackingState.TRACK,
                    "Valid Solution Available"
                )

        return self.state

    def recognition_allowed(self):

        return self.state in {

            TrackingState.READ,

            TrackingState.TRACK
        }

    def get_statistics(self):

        return {

            "current_state": self.state.name,

            "total_frames": self.frame_id,

            "transition_count":
                len(self.transition_history),

            "stable_frames":
                self.stable_frames,

            "failed_frames":
                self.failed_frames
        }

class T4StatefulRuntime(T4IntegratedRuntime):

    def __init__(self, words=H_WORDS):

        super().__init__(words)
        self.vote_evidence = ShortGapVotes()
        self.state_controller = (
            T4IntegratedStateController()
        )

        self.state_frame_counts = {

            state.name: 0

            for state in TrackingState
        }

        self.state_records = []

        self.state_gate_rejections = 0

    @property
    def current_state(self):

        return self.state_controller.state

    def update(
        self,
        frame,
        occlusion_mask=None,
        normalize_lighting=False,
        occlusion_provider=None
    ):

        if self.closed:

            raise RuntimeError(
                "Runtime is closed"
            )

        start = perf_counter()

        self.frame_id += 1

        self.stats["total_frames"] += 1

        output = T4IntegratedOutput(

            frame_id=self.frame_id,

            session_id=self.session_id
        )

        # ---------------------------------
        # 1. Tracking and geometry
        # ---------------------------------

        tracking = self.tracker.update(frame)

        geometry = self.tracker.get_geometry()

        output.tracking_good = (
            tracking["tracking_good"]
        )

        output.geometry_valid = (
            tracking["geometry_valid"]
        )

        output.full_detection = (
            tracking["full_detection"]
        )

        output.periodic_anchor_check = tracking.get("drift_check", "NOT_DUE") != "NOT_DUE"
        output.geometry = geometry

        output.reason = tracking["reason"]

        # ---------------------------------
        # 2. Recognition stability gate
        # ---------------------------------

        defer_reading = False
        if occlusion_provider is not None and output.geometry_valid and output.tracking_good:
            occlusion_mask, defer_reading = occlusion_provider(frame, geometry, self.session_id)

        allowed, reason = evaluate_recognition_gate(
            tracking,
            geometry
        )

        visibility = None

        if (
            occlusion_mask is not None
            and output.geometry_valid
            and geometry is not None
        ):

            visibility = (
                h_calculate_cell_visibility(
                    occlusion_mask,
                    geometry
                )
            )

            output.occlusion_ratio = float(

                np.mean(1.0 - visibility)
            )

            if (
                output.occlusion_ratio
                > SM_MAX_OCCLUSION
            ):

                allowed = False

                reason = "Excessive Occlusion"

        if defer_reading and allowed:
            allowed, reason = False, "AR Occlusion: Reading Deferred"

        output.frame_stable = allowed

        # ---------------------------------
        # 3. State transition before reading
        # ---------------------------------

        self.state_controller.begin_frame(

            geometry_valid=
                output.geometry_valid,

            tracking_good=
                output.tracking_good,

            stable=allowed,

            tracker_initialized=
                self.tracker.initialized
        )

        # ---------------------------------
        # 4. Invalid geometry
        # ---------------------------------

        if not output.geometry_valid:
            self.vote_evidence.reset()
            self.handle_tracking_loss()

            self.clear_output()

            self.async_reader.poll(
                current_stable=False
            )

            output.recognition_status = (
                "INVALID_GEOMETRY"
            )

            return self.finalize(output, start)

        self.stats["valid_geometry_frames"] += 1

        if not self.active:

            self.start_session()

        output.session_id = self.session_id

        # ---------------------------------
        # 5. State and stability gating
        # ---------------------------------

        state_allowed = (
            self.state_controller
            .recognition_allowed()
        )

        if not allowed or not state_allowed:
            preserve = (state_allowed and output.tracking_good and
                        not output.full_detection and
                        reason in {"Excessive Motion", "Motion Blur Detected", "Unstable Frame",
                                   "AR Occlusion: Reading Deferred", "Excessive Occlusion"} and
                        self.vote_evidence.pause(start, self.session_id))
            self.handle_instability(preserve_votes=preserve)
            if not preserve:
                self.vote_evidence.reset()
                self.temporal.reset()
            output.vote_resume = "PAUSED" if preserve else "CLEARED"

            self.clear_output()

            self.async_reader.poll(
                current_stable=False
            )

            if not state_allowed:

                self.state_gate_rejections += 1

                output.recognition_status = (

                    "BLOCKED_BY_STATE_"
                    + self.current_state.name
                )

            else:

                output.recognition_status = reason

            if (
                self.current_state
                == TrackingState.TRACK
            ):

                self.state_controller.finish_frame(
                    solution_valid=False,
                    stable=False
                )

            return self.finalize(output, start)

        if self.vote_evidence.paused_at is not None:
            try:
                signature = grid_signature(frame, geometry)
                keep = self.vote_evidence.resume(signature, start, self.session_id)
            except (ValueError, KeyError, cv2.error, np.linalg.LinAlgError):
                keep = False
                self.vote_evidence.reset()
            output.vote_resume = "RETAINED" if keep else "CLEARED"
            if not keep:
                self.temporal.reset()
                self.async_reader.invalidate()
                self.pending_visibility = None
        self.was_stable = True
        self.stats["stable_frames"] += 1

        # ---------------------------------
        # 6. Collect asynchronous result
        # ---------------------------------

        result, status = self.async_reader.poll(
            current_stable=True
        )

        output.recognition_status = status

        previous_matrix = (

            self.stable_matrix.copy()

            if self.stable_matrix is not None

            else None
        )

        if result is not None:

            snapshot_visibility = (
                self.pending_visibility
            )

            self.pending_visibility = None

            self.process_recognition(

                result.recognition,

                result.frame_id,

                result.session_id,

                output,

                cell_visibility=
                    snapshot_visibility
            )
            if output.recognition_accepted and not output.new_puzzle:
                if self.vote_evidence.reference is None or self.vote_evidence.session != self.session_id:
                    try:
                        self.vote_evidence.remember(grid_signature(frame, geometry), self.session_id)
                    except (ValueError, KeyError, cv2.error, np.linalg.LinAlgError):
                        self.vote_evidence.reset()
            if output.new_puzzle:
                self.vote_evidence.reset()
        if not self.async_reader.is_busy():

            self.pending_visibility = None

        # ---------------------------------
        # 7. Detect stable matrix changes
        # ---------------------------------

        matrix_changed = (

            previous_matrix is not None

            and self.stable_matrix is not None

            and not np.array_equal(
                previous_matrix,
                self.stable_matrix
            )
        )

        solution_available = (

            self.solution is not None

            and self.stable_matrix is not None

            and self.active

            and not output.new_puzzle
        )

        self.state_controller.finish_frame(

            solution_valid=solution_available,

            new_puzzle=output.new_puzzle,

            matrix_changed=matrix_changed,

            stable=allowed
        )

        # ---------------------------------
        # 8. Submit the next recognition job
        # ---------------------------------

        if self.state_controller.recognition_allowed():

            submitted, status = (
                self.async_reader.submit(

                    frame,

                    geometry,

                    tracking,

                    frame_id=self.frame_id,

                    normalize_lighting=
                        normalize_lighting
                )
            )

            output.recognition_submitted = (
                submitted
            )

            if submitted:

                self.pending_visibility = (

                    visibility.copy()

                    if visibility is not None

                    else None
                )

                self.stats[
                    "recognition_submissions"
                ] += 1

                if normalize_lighting:

                    self.stats[
                        "illumination_submissions"
                    ] += 1

            if not output.recognition_accepted:

                output.recognition_status = status

        return self.finalize(output, start)

    def finalize(self, output, start):

        output = super().finalize(
            output,
            start
        )

        output.state = self.current_state.name

        # A solution may be exposed only in TRACK.

        if (

            self.current_state
            != TrackingState.TRACK

            or not output.geometry_valid

            or not output.frame_stable
        ):

            output.solution = None

            output.matrix = None

            output.confidence = None

            output.solution_valid = False

        self.state_frame_counts[
            output.state
        ] += 1

        self.state_records.append({

            "frame_id": output.frame_id,

            "session_id": output.session_id,

            "state": output.state,

            "geometry_valid":
                output.geometry_valid,

            "tracking_good":
                output.tracking_good,

            "frame_stable":
                output.frame_stable,

            "recognition_submitted":
                output.recognition_submitted,

            "recognition_accepted":
                output.recognition_accepted,

            "solution_valid":
                output.solution_valid,

            "new_puzzle":
                output.new_puzzle,

            "full_detection":
                output.full_detection,

            "processing_ms":
                output.processing_ms,

            "recognition_status":
                output.recognition_status,

            "search_status":
                output.search_status
        })

        return output

    def get_statistics(self):

        statistics = super().get_statistics()

        statistics.update({

            "current_state":
                self.current_state.name,

            "state_frame_counts":
                self.state_frame_counts.copy(),

            "state_gate_rejections":
                self.state_gate_rejections,

            "state_transitions":
                len(
                    self.state_controller
                    .transition_history
                )
        })

        return statistics