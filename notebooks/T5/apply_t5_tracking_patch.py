"""Activate the existing T4 spatial quality check on RANSAC inliers."""
import ast
from pathlib import Path


OLD = """                inlier_ratio,

                reprojection_error
            )
        )

        if not tracking_good:"""
NEW = """                inlier_ratio,

                reprojection_error,
                points=good_old[inlier_mask],
                corners=data["corners"]
            )
        )

        if not tracking_good:"""


def apply_patch(path):
    path = Path(path)
    original = path.read_bytes()
    source = original.decode("utf-8").replace("\r\n", "\n")
    if source.count(NEW) == 1 and OLD not in source:
        return "Already patched"
    if source.count(OLD) != 1 or NEW in source:
        raise RuntimeError("Unexpected T4 version: no changes made")
    updated = source.replace(OLD, NEW, 1)
    ast.parse(updated)
    backup = path.with_suffix(".py.t5-original")
    if backup.exists() and backup.read_bytes() != original:
        raise RuntimeError("Backup conflict: no changes made")
    if not backup.exists():
        backup.write_bytes(original)
    if b"\r\n" in original:
        updated = updated.replace("\n", "\r\n")
    path.write_bytes(updated.encode("utf-8"))
    return "Spatial check enabled; backup: " + backup.name


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    print(apply_patch(root / "src/T4/runtime.py"))
