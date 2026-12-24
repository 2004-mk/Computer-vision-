"""T5.7: T4 owns tracking/recognition; T5 owns cached AR and display state."""
from dataclasses import dataclass
from time import perf_counter
from colorsys import hsv_to_rgb
import numpy as np

from .ar_state import ARSessionGate
from .recovery import FastRecovery
from .occlusion import OcclusionDetector, _warp
from .overlay import AROverlayBuilder, PALETTE
from .pose_smoothing import PoseSmoother
from .projection import ARProjector, project_points


def palette_for(count):
    colors = list(PALETTE)
    i = 0
    while len(colors) < count:
        rgb = hsv_to_rgb((i*.61803398875)%1, .7, .95)
        color = tuple(int(c*255) for c in rgb[::-1])
        if color not in colors:
            colors.append(color)
        i += 1
    return tuple(colors)


def _offline_align(frame, geometry):
    w,h = geometry["warp_width"],geometry["warp_height"]
    H = np.diag([127/(w-1),127/(h-1),1.]) @ geometry["homography_matrix"]
    gray = np.rint(frame @ np.array([.114,.587,.299])).astype(np.uint8)
    return _warp(gray,H,(128,128),"numpy")


def filter_occluded_points(points, geometry, mask):
    """Previous points now belong to the CURRENT raw frame, not smoothed pose."""
    if points is None or not len(points):
        return points
    p = project_points(geometry["homography_matrix"],np.asarray(points).reshape(-1,2))
    h,w = mask.shape
    p *= [(w-1)/(geometry["warp_width"]-1),(h-1)/(geometry["warp_height"]-1)]
    x,y = np.rint(p).astype(int).T
    inside = (x>=0)&(x<w)&(y>=0)&(y<h)
    keep = inside.copy()
    keep[inside] &= ~mask[y[inside],x[inside]]
    return points[keep]


@dataclass
class ARFrame:
    image: np.ndarray
    output: object
    status: str
    words: tuple = ()
    identity: float | None = None
    occlusion: float | None = None
    pose_delta_px: float | None = None
    render_corners: object = None
    processing_ms: float = 0.
    redetected: bool = False
    overlay_builds: int = 0
    recovery_status: str = "NONE"
    recovery_ms: float | None = None


class ARPipeline:
    def __init__(self, words, *, runtime=None, backend="opencv", normalize_lighting=False):
        self.words = tuple(dict.fromkeys(str(w).strip().upper() for w in words if str(w).strip()))
        if not self.words or any(not w.isascii() or not w.isalpha() for w in self.words):
            raise ValueError("Provide at least one A-Z word")
        if runtime is None:
            from src.T4 import T4StatefulRuntime
            runtime = T4StatefulRuntime(self.words)
            from inspect import signature
            if "occlusion_provider" not in signature(runtime.update).parameters:
                runtime.close()
                raise RuntimeError("Run the T5.7 integration patch in the notebook first.")
        self.runtime = runtime
        self.backend = backend
        self._errors = (ValueError, KeyError, TypeError, np.linalg.LinAlgError)
        if backend == "opencv":
            import cv2 as cv
            self._errors += (cv.error,)
        self.normalize_lighting = normalize_lighting
        self.gate = ARSessionGate(**({"align":_offline_align} if backend=="numpy" else {}))
        self.detector = OcclusionDetector(backend=backend)
        self.builder = AROverlayBuilder(palette=palette_for(len(self.words)))
        self.smoother = PoseSmoother(backend=backend)
        self.projector = ARProjector(backend=backend)
        self.redetection_count = 0
        self.recovery = (FastRecovery() if backend=="opencv"
                         and hasattr(runtime.tracker,"recover_from_geometry") else None)
        self._clear()

    def _clear(self):
        self.gate.reset()
        self.detector.reset()
        self.builder.clear()
        self.smoother.reset()
        self._overlay = self._solution = self._result = None
        self._session = None
        self._stable = self._weak = 0
        self._reference_error = False

    def reset(self, *, keep_recovery=False):
        """Explicit reset discards the keyframe; automatic tracking loss may retain it."""
        if self.recovery is not None and not keep_recovery:
            self.recovery.clear()
        self.runtime.handle_tracking_loss()
        controller = self.runtime.state_controller
        controller.machine.reset()
        controller.stable_frames = controller.failed_frames = 0
        tracker = self.runtime.tracker
        if tracker.initialized and hasattr(tracker,"tracking_losses"):
            tracker.tracking_losses += 1
            tracker.recovery_start = perf_counter()
        tracker.initialized = False
        tracker.tracking_data = None
        tracker.consecutive_failures = 0
        tracker.last_detection_frame = -1000
        self._clear()
        self.redetection_count += 1

    def close(self):
        self.runtime.close()

    def _current_mask(self, frame, geometry, session_id):
        """Called inside T4 after current-frame tracking, before recognition."""
        if self.detector.reference is None or self.detector.session != session_id:
            return None, False
        try:
            self._result = self.detector.detect(frame,geometry,session_id=session_id)
            mask = self.detector.rectified_mask(self._result,geometry)
            # Known foreground: no expensive reading until clear. Tiny masks
            # still flow to T4's existing cell-visibility protection.
            return mask, self._result.ratio >= .02
        except self._errors:
            self._reference_error = True
            return np.full((geometry["warp_height"],geometry["warp_width"]),255,np.uint8),True

    def _try_recovery(self, frame, timestamp):
        rec = self.recovery
        if rec is None or not rec.active(timestamp) or self.runtime.tracker.initialized:
            return
        try:
            geometry = rec.propose(frame,timestamp)
            if geometry is not None:
                rec.matched = self.runtime.tracker.recover_from_geometry(frame,geometry)
        except self._errors + (RuntimeError,):
            rec.matched = False

    def _restore_recovery(self, frame, out, timestamp):
        """Rebind canonical solution to a new session only after current T4 geometry passes."""
        rec = self.recovery
        if rec is None or not rec.active(timestamp) or not rec.matched:
            return False
        if not (out.geometry_valid and out.tracking_good and out.frame_stable
                and out.state in {"READ","TRACK"}):
            return False
        if out.new_puzzle or out.search_status in {"NEW_PUZZLE","CONFIRMING_NEW_PUZZLE"}:
            rec.clear()
            return False
        try:
            if not rec.verify(frame,out.geometry):
                rec.clear()
                return False
            key = rec.key
            if (out.solution_valid and out.solution is not None
                    and not np.array_equal(out.solution["matrix"],key["solution"]["matrix"])):
                rec.clear()
                return False
            self.gate.reset()
            self.gate.session = out.session_id
            self.gate.last_time = timestamp
            self.gate.solution = key["solution"]
            self.gate.reference = key["reference"]
            self.gate.layout = key["layout"]
            self.detector.reference = key["occlusion_reference"].copy()
            self.detector.layout = key["occlusion_layout"]
            self.detector.session = out.session_id
            self._result = self.detector.detect(frame,out.geometry,session_id=out.session_id)
            if self._result.ratio > .02:
                # The strict shortcut requires a fully visible, matching sheet.
                self.gate.reset()
                self.detector.reset()
                self._result = None
                rec.clear()
                return False
            self._solution = self.gate.solution
            self._overlay = key["overlay"]
            return True
        except self._errors:
            self.gate.reset()
            self.detector.reset()
            self._result = None
            self._solution = self._overlay = None
            rec.clear()
            return False

    def update(self, frame, timestamp=None):
        start = perf_counter()
        timestamp = start if timestamp is None else timestamp
        self._result = None
        self._reference_error = False
        self._try_recovery(frame,timestamp)
        out = self.runtime.update(frame,normalize_lighting=self.normalize_lighting,
                                  occlusion_provider=self._current_mask)
        if self._session != out.session_id:
            self._clear()
            self._session = out.session_id
            if self.recovery is not None and not self.recovery.active(timestamp):
                self.recovery.clear()
        rec = self.recovery
        if rec is not None:
            if out.new_puzzle or out.search_status in {"NEW_PUZZLE","CONFIRMING_NEW_PUZZLE"}:
                rec.clear()
            elif rec.active(timestamp) and out.full_detection and not getattr(out,"periodic_anchor_check",False):
                # The normal detector chose a new canonical coordinate system.
                # Never attach the old cached overlay to it.
                if out.geometry_valid: rec.clear()
        restored = self._restore_recovery(frame,out,timestamp)
        recovery_status = "SEARCHING" if rec is not None and rec.active(timestamp) else "NONE"
        recovery_ms = None
        result = self._result
        visible_mask = None if result is None else self.detector.rectified_mask(result,out.geometry,size=128)
        trusted_before = self.gate.solution is not None and not self.gate.suspended
        decision = self.gate.update(frame,out,timestamp,occlusion_mask=visible_mask)
        view = frame.copy()
        rendered_words = ()
        pose = delta = None
        status = decision.status
        redetect = decision.request_redetection or self._reference_error

        try:
            if not out.geometry_valid or not out.tracking_good or out.new_puzzle:
                self.detector.reset()
                self._stable = 0
            elif result is not None:
                # Also exclude current occluder pixels from NEXT frame's LK features.
                data = self.runtime.tracker.tracking_data
                if data is not None:
                    data["prev_points"] = filter_occluded_points(data["prev_points"],out.geometry,result.mask)

            if decision.solution is not None and not redetect:
                if self.detector.reference is None:
                    # No fixed reference picture. Bootstrap only after 3
                    # consecutive stable, solved and fully visible live frames.
                    if out.solution_valid and out.frame_stable:
                        self._stable += 1
                    else:
                        self._stable = 0
                    if self._stable >= 3:
                        try:
                            self.detector.capture(frame,out.geometry,session_id=out.session_id)
                        except ValueError:
                            self._stable = 0
                            status = "WAIT_CLEAN_REFERENCE"
                        if self.detector.reference is not None:
                            result = self.detector.detect(frame,out.geometry,session_id=out.session_id)
                    else:
                        status = "WAIT_CLEAN_REFERENCE"
                if result is not None:
                    if self._weak >= 5:
                        redetect = True
                        status = "POSE_RECHECK"
                    else:
                        if decision.solution is not self._solution:
                            self._overlay = self.builder.build(out.geometry,decision.solution,session_id=out.session_id)
                            self._solution = decision.solution
                        pose = self.smoother.update(out.geometry,timestamp,session_id=out.session_id)
                        projected = self.projector.project(self._overlay,pose,frame.shape)
                        projected = self.detector.mask_projection(result,projected,out.geometry)
                        view = self.projector.composite(frame,projected)
                        rendered_words = self._overlay.words
                        delta = float(np.mean(np.linalg.norm(pose["corners"]-out.geometry["corners"],axis=1)))
                    weak = decision.identity_score is not None and decision.identity_score < .92
                    self._weak = self._weak+1 if weak and result.ratio < .02 and out.frame_stable else 0
            else:
                self.smoother.reset()
                self._stable = 0
            if decision.solution is None and not out.geometry_valid:
                self.builder.clear()
                self._solution = self._overlay = None
        except self._errors:
            redetect = True
            status = "INVALID_RENDER_GEOMETRY"
        if restored and not redetect and rendered_words:
            recovery_status = "VERIFIED"
            recovery_ms = (timestamp-rec.lost_at)*1000
            rec.successes += 1
            rec.lost_at = None
            rec.matched = False
            status = "FAST_RECOVERED"
        elif restored:
            # Failed normal AR validation: do not keep a rebound solution.
            redetect = True
            if rec is not None: rec.clear()
        if (rec is not None and rec.key is None and not redetect
                and decision.status=="VERIFIED" and rendered_words
                and result is not None and result.ratio <= .01 and out.frame_stable):
            try:
                rec.capture(frame,out.geometry,self.gate,self.detector,self._overlay,timestamp)
            except self._errors:
                pass
        if redetect:
            view = frame.copy()
            rendered_words = ()
            keep = (rec is not None and rec.key is not None and trusted_before
                    and status in {"TRACKING_LOST","TRACKING_GAP","IDENTITY_UNCERTAIN",
                                   "EXCESSIVE_OCCLUSION","POSE_RECHECK"})
            if keep: rec.arm(timestamp)
            self.reset(keep_recovery=keep)
            pose = None
            delta = None
        return ARFrame(view,out,status,rendered_words,decision.identity_score,
                       None if result is None else result.ratio,delta,
                       None if pose is None else pose["corners"],
                       (perf_counter()-start)*1000,redetect,self.builder.build_count,
                       recovery_status,recovery_ms)
