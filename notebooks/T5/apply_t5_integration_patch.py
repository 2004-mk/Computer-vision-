"""Small guarded T4 patch; preserves existing API and the original backup."""
import ast
from pathlib import Path
from apply_t5_tracking_patch import apply_patch as apply_tracking_patch

CHANGES = (
    ('    def update(\n        self,\n        frame,\n        occlusion_mask=None,\n        normalize_lighting=False\n    ):',
     '    def update(\n        self,\n        frame,\n        occlusion_mask=None,\n        normalize_lighting=False,\n        occlusion_provider=None\n    ):'),
    ('        # 2. Recognition stability gate\n        # ---------------------------------\n\n        allowed, reason = evaluate_recognition_gate(',
     '        # 2. Recognition stability gate\n        # ---------------------------------\n\n        defer_reading = False\n        if occlusion_provider is not None and output.geometry_valid and output.tracking_good:\n            occlusion_mask, defer_reading = occlusion_provider(frame, geometry, self.session_id)\n\n        allowed, reason = evaluate_recognition_gate('),
    ('        output.frame_stable = allowed\n\n        # ---------------------------------\n        # 3. State transition before reading',
     '        if defer_reading and allowed:\n            allowed, reason = False, "AR Occlusion: Reading Deferred"\n\n        output.frame_stable = allowed\n\n        # ---------------------------------\n        # 3. State transition before reading'),
    ('        output.recognition_accepted = True\n\n        self.stats["accepted_readings"] += 1',
     '        output.recognition_accepted = True\n        output.reading_matrix = recognition.matrix.copy()\n\n        self.stats["accepted_readings"] += 1'),
    ('    reason: str = \'\'\n\nclass T4IntegratedRuntime:',
     '    reason: str = \'\'\n    reading_matrix: object = None\n\nclass T4IntegratedRuntime:'),
    ('def detect_live_t2_geometry(frame):',
     'def detect_live_t2_geometry(frame, candidate_max_width=640):'),
    ('    counts, candidates = find_candidates(frame)\n\n    accepted_geometries = []',
     '''    # T1: find candidate contours on a smaller image, validate/refine at full resolution.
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

    accepted_geometries = []'''),
    ('    if not accepted_geometries:\n        return None\n\n    # Select by content quality, then area',
     '''    if not accepted_geometries:
        # Keep the original full-resolution detection as a recovery fallback.
        if candidate_max_width and fw > candidate_max_width:
            return detect_live_t2_geometry(frame, candidate_max_width=None)
        return None

    # Select by content quality, then area'''),
)
# The first update method also occurs in the older T4 class. Limit edits to
# T4StatefulRuntime for the first three changes.
def apply_integration_patch(path):
    path = Path(path)
    apply_tracking_patch(path)
    original = path.read_bytes()
    source = original.decode("utf-8").replace("\r\n","\n")
    head, tail = source.split("class T4StatefulRuntime(T4IntegratedRuntime):",1)
    parts = [head,tail]
    changed = False
    for i,(before,after) in enumerate(CHANGES):
        idx = 1 if i < 3 else 0
        segment = parts[idx]
        if segment.count(after) == 1:
            continue
        if segment.count(before) != 1:
            raise RuntimeError(f"Unexpected T4 integration patch target {i+1}; no integration changes made")
        parts[idx] = segment.replace(before,after,1)
        changed = True
    if not changed:
        return "T5 integration patch already applied"
    updated = "class T4StatefulRuntime(T4IntegratedRuntime):".join(parts)
    ast.parse(updated)
    backup = path.with_suffix(".py.t5-before-integration")
    if backup.exists() and backup.read_bytes() != original:
        raise RuntimeError("Integration backup conflict; no integration changes made")
    if not backup.exists():
        backup.write_bytes(original)
    if b"\r\n" in original:
        updated = updated.replace("\n","\r\n")
    path.write_bytes(updated.encode("utf-8"))
    return "T5 integration hooks enabled; backup: "+backup.name


if __name__=="__main__":
    root=Path(__file__).resolve().parents[2]
    print(apply_integration_patch(root/"src/T4/runtime.py"))
