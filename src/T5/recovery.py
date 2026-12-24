from copy import deepcopy
import numpy as np

from .projection import project_points
from .ar_state import _layout

KEYS = ("corners", "homography_matrix", "inverse_homography_matrix",
        "grid_rows", "grid_columns", "warp_width", "warp_height",
        "destination_points", "row_centers", "column_centers",
        "row_boundaries", "column_boundaries")


def geometry_after_motion(geometry, motion):
    g = {k:deepcopy(geometry[k]) for k in KEYS}
    inverse = np.asarray(motion, float) @ g["inverse_homography_matrix"]
    g["inverse_homography_matrix"] = inverse
    g["homography_matrix"] = np.linalg.inv(inverse)
    g["corners"] = project_points(inverse, g["destination_points"]).astype(np.float32)
    g["source_points"] = g["corners"].copy()
    _layout(g)
    return g


def cell_agreement(reference, current):
    a, b = np.asarray(reference,float), np.asarray(current,float)
    if a.shape != b.shape or a.ndim != 3 or not a.size:
        return None
    a = a.reshape(-1,a.shape[-2]*a.shape[-1])
    b = b.reshape(a.shape)
    a = a-a.mean(axis=1,keepdims=True)
    b = b-b.mean(axis=1,keepdims=True)
    na,nb = np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1)
    if not np.isfinite(a).all() or not np.isfinite(b).all() or np.any(na<5*np.sqrt(a.shape[1])) or np.any(nb<5*np.sqrt(a.shape[1])):
        return None
    scores = (a*b).sum(axis=1)/(na*nb)
    return float(scores.min()),float(np.median(scores))


def identity_ok(reference,current):
    scores = cell_agreement(reference,current)
    return scores is not None and scores[0] >= .88 and scores[1] >= .95


class FastRecovery:
    def __init__(self, *, lifetime=4., retry_interval=.15):
        self.lifetime, self.retry_interval = lifetime,retry_interval
        self._orb = None
        self.clear()
        self.attempts = self.successes = 0

    def clear(self):
        self.key = None
        self.lost_at = None
        self.matched = False
        self.last_attempt = -1e9

    def arm(self, timestamp):
        if self.key is not None and self.lost_at is None:
            self.lost_at = timestamp
            self.matched = False

    def active(self, timestamp):
        if self.lost_at is None or self.key is None:
            return False
        if not 0 <= timestamp-self.lost_at <= self.lifetime:
            self.clear()
            return False
        return True

    @staticmethod
    def _cells(frame,g):
        import cv2 as cv
        gray = cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
        w,h = int(g["warp_width"]),int(g["warp_height"])
        aligned = cv.warpPerspective(gray,g["homography_matrix"],(w,h))
        rows,cols = np.rint(g["row_boundaries"]).astype(int),np.rint(g["column_boundaries"]).astype(int)
        cells = []
        for y0,y1 in zip(rows[:-1],rows[1:]):
            for x0,x1 in zip(cols[:-1],cols[1:]):
                cell = aligned[y0:y1,x0:x1]
                if min(cell.shape)<5: raise ValueError("Cell too small")
                cells.append(cv.resize(cell,(24,24),interpolation=cv.INTER_AREA))
        return np.stack(cells)

    def _features(self, frame, corners=None):
        import cv2 as cv

        height, width = frame.shape[:2]
        reduced_width = min(width, 960)
        reduced_height = max(1, round(height * reduced_width / width))
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        if reduced_width != width:
            gray = cv.resize(gray, (reduced_width, reduced_height), interpolation=cv.INTER_AREA)
        scale = np.array([width / reduced_width, height / reduced_height])
        mask = None
        if corners is not None:
            mask = np.zeros_like(gray)
            reduced_corners = (np.asarray(corners) + .5) / scale - .5
            cv.fillConvexPoly(mask, np.rint(reduced_corners).astype(np.int32), 255)
        if self._orb is None:
            self._orb = cv.ORB_create(nfeatures=1600, edgeThreshold=15, fastThreshold=12)
        points, descriptors = self._orb.detectAndCompute(gray, mask)
        if descriptors is None:
            return np.empty((0, 2), np.float32), None
        xy = (np.array([point.pt for point in points], np.float32) + .5) * scale - .5
        return xy.astype(np.float32), descriptors

    def capture(self,frame,g,gate,detector,overlay,timestamp):
        if timestamp-self.last_attempt < .5:
            return
        self.last_attempt = timestamp
        points, descriptors = self._features(frame, g['corners'])
        if descriptors is None or len(points)<40:
            return
        cells = self._cells(frame,g)
        if not identity_ok(cells,cells): return
        self.key = dict(geometry={k:deepcopy(g[k]) for k in KEYS},
                        points=points,
                        descriptors=descriptors,cells=cells,
                        solution=deepcopy(gate.solution),reference=deepcopy(gate.reference),
                        layout=gate.layout,occlusion_reference=detector.reference.copy(),
                        occlusion_layout=detector.layout,overlay=overlay)
        self.last_attempt = -1e9

    def verify(self,frame,geometry):
        return self.key is not None and _layout(geometry)==self.key["layout"] and identity_ok(
            self.key["cells"], self._cells(frame,geometry))

    def propose(self,frame,timestamp):
        if not self.active(timestamp) or timestamp-self.last_attempt < self.retry_interval:
            return None
        self.last_attempt = timestamp
        self.attempts += 1
        import cv2 as cv
        from src.T4.runtime import spatial_distribution_ok
        key = self.key
        points, desc = self._features(frame)
        if desc is None or len(desc)<2:
            return None
        bf = cv.BFMatcher(cv.NORM_HAMMING)
        def ratio_matches(a,b):
            return {pair[0].queryIdx:pair[0].trainIdx for pair in bf.knnMatch(a,b,k=2)
                    if len(pair)==2 and pair[0].distance<.75*pair[1].distance}
        forward,back = ratio_matches(key["descriptors"],desc),ratio_matches(desc,key["descriptors"])
        matches = [(a,b) for a,b in forward.items() if back.get(b)==a]
        if len(matches)<20: return None
        src = np.array([key["points"][a] for a,b in matches],np.float32)
        dst = np.array([points[b] for a,b in matches],np.float32)
        H,inliers = cv.findHomography(src,dst,cv.RANSAC,2.5)
        if H is None or inliers is None: return None
        keep = inliers.ravel().astype(bool)
        if keep.sum()<20 or keep.mean()<.65: return None
        if not spatial_distribution_ok(src[keep],key["geometry"]["corners"]): return None
        if np.mean(np.linalg.norm(project_points(H,src[keep])-dst[keep],axis=1))>2.: return None
        g = geometry_after_motion(key["geometry"],H)
        corners = np.ascontiguousarray(g["corners"],np.float32)
        h,w = frame.shape[:2]
        if (not cv.isContourConvex(corners) or
            cv.contourArea(corners,oriented=True)*cv.contourArea(key["geometry"]["corners"].astype(np.float32),oriented=True)<=0 or
            np.any(corners<1) or np.any(corners[:,0]>=w-1) or np.any(corners[:,1]>=h-1)):
            return None
        if not spatial_distribution_ok(dst[keep],corners): return None
        if not self.verify(frame,g): return None
        return g
