from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np

from src.T3.word_search import load_words
from src.T4.search import T4WordSearchAdapter
from src.T5.integration import palette_for
from src.T5.overlay import AROverlayBuilder
from src.T5.recovery import geometry_after_motion


def example(root):
    root = Path(root)
    image = cv.imread(str(root / "data/snapshots/live_testing/run_20261215_104936/T01_baseline_front.jpg"))
    if image is None:
        raise FileNotFoundError("T01 baseline image is missing")
    with np.load(root / "outputs/t2/real_world_geometry/T01/perspective_data.npz") as data:
        geometry = {key: data[key].item() if data[key].ndim == 0 else data[key] for key in data.files}
    geometry["corners"] = geometry["source_points"].copy()
    fixture = root / "data/T3/fixtures/computer_vision"
    matrix = np.array([list(line.strip()) for line in (fixture / "ground_truth.txt").read_text().splitlines() if line.strip()])
    words = load_words(fixture / "words.txt")
    solution = T4WordSearchAdapter().search(matrix, words)
    return image, geometry, solution, words


def overlay_for(geometry, solution, words):
    return AROverlayBuilder(palette=palette_for(len(words))).build(geometry, solution, session_id=1)


def moved(image, geometry, dx=8, dy=5):
    motion = np.array([[1., 0, dx], [0, 1., dy], [0, 0, 1.]])
    frame = cv.warpPerspective(image, motion, (image.shape[1], image.shape[0]))
    return frame, geometry_after_motion(geometry, motion)


def verified_output(geometry, solution, **updates):
    values = dict(session_id=1, frame_id=1, new_puzzle=False, search_status="SEARCH_COMPLETED",
                  full_detection=False, periodic_anchor_check=False, geometry_valid=True,
                  tracking_good=True, state="TRACK", solution_valid=True, solution=solution,
                  frame_stable=True, geometry=geometry, recognition_status="RESULT_ACCEPTED",
                  reading_matrix=solution["matrix"])
    return SimpleNamespace(**(values | updates))


def show(*items):
    figure, axes = plt.subplots(1, len(items), figsize=(6 * len(items), 5), squeeze=False)
    for axis, (title, image) in zip(axes[0], items):
        axis.imshow(cv.cvtColor(image, cv.COLOR_BGR2RGB) if image.ndim == 3 else image, cmap="gray")
        axis.set_title(title)
        axis.axis("off")
    plt.show()
