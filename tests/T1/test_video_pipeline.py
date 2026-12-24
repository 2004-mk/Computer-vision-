import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def load_module(name, fake_cv, modules=None):
    spec = importlib.util.spec_from_file_location(f"src.T1.{name}_test", ROOT / "src" / "T1" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"cv2": fake_cv, **(modules or {})}):
        spec.loader.exec_module(module)
    return module


class VideoPipelineTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((40, 80, 3), np.uint8)
        self.cv = Mock(CAP_ANY=0, CAP_PROP_FRAME_WIDTH=3, CAP_PROP_FRAME_HEIGHT=4,
                       IMREAD_COLOR=1, WINDOW_NORMAL=0, FONT_HERSHEY_SIMPLEX=0, INTER_AREA=3)
        self.capture = self.cv.VideoCapture.return_value
        self.capture.isOpened.return_value = True
        self.capture.getBackendName.return_value = "MOCK"
        self.cv.imread.return_value = self.frame
        self.cv.resize.side_effect = lambda frame, size, **kwargs: np.zeros(
            (size[1], size[0], 3), np.uint8)
        self.cv.imwrite.return_value = True
        self.video = load_module("video_source", self.cv)
        self.loop = load_module("live_loop", self.cv)

    def test_camera_resolution_read_and_idempotent_release(self):
        self.capture.read.side_effect = [(True, self.frame), (False, None)]
        with self.video.VideoSource(1, camera_size=(1280, 720)) as source:
            self.cv.VideoCapture.assert_called_once_with(1, 0)
            self.capture.set.assert_any_call(3, 1280)
            self.capture.set.assert_any_call(4, 720)
            self.assertTrue(source.read()[0])
            self.assertEqual(source.read(), (False, None))
            self.assertEqual(source.frames_read, 1)
            self.assertEqual(source.backend_name, "MOCK")
        source.release()
        self.capture.release.assert_called_once()
        self.assertFalse(source.isOpened())

    def test_invalid_source_and_unopened_capture(self):
        with self.assertRaises(ValueError):
            self.video.VideoSource(0, camera_size=(0, 500))
        self.cv.VideoCapture.assert_not_called()
        self.capture.isOpened.return_value = False
        with self.assertRaises(RuntimeError):
            self.video.VideoSource(0)
        self.capture.release.assert_called_once()

    def test_video_file_end(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.avi"
            path.touch()
            self.capture.read.side_effect = [(True, self.frame), (False, None)]
            with self.video.VideoSource(path) as source:
                self.assertEqual(source.source_type, "video")
                self.assertTrue(source.read()[0])
                self.assertEqual(source.read(), (False, None))
            self.cv.VideoCapture.assert_called_once_with(str(path))

    def test_image_order_unreadable_and_end(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("img10.jpg", "img1.jpg", "img2.JPG", "ignore.txt"):
                (Path(folder) / name).touch()
            self.cv.imread.side_effect = [None, self.frame, self.frame]
            with self.video.VideoSource(folder) as source:
                self.assertEqual(source.total_images, 3)
                with self.assertWarns(RuntimeWarning):
                    self.assertTrue(source.read()[0])
                self.assertEqual(source.current_image_path.name, "img2.JPG")
                self.assertTrue(source.read()[0])
                self.assertEqual(source.current_image_path.name, "img10.jpg")
                self.assertEqual(source.read(), (False, None))
                self.assertEqual(source.frames_read, 2)

    def test_live_loop_pause_snapshot_exit_and_original_frame(self):
        self.capture.read.side_effect = [(True, self.frame), (True, self.frame)]
        self.cv.waitKey.side_effect = [32, ord("s"), 32, ord("q")]
        with tempfile.TemporaryDirectory() as folder:
            result = self.loop.run_live_loop(self.video.VideoSource(0), folder, detection_max_width=40)
        self.assertEqual(result["frames_processed"], 2)
        self.assertEqual(result["fps_measurements"], 0)
        self.assertEqual(result["snapshots_saved"], 1)
        self.assertTrue(result["camera_released"])
        self.assertIs(self.cv.imwrite.call_args.args[1], self.frame)
        self.assertEqual(self.cv.resize.call_args.args[1], (40, 20))

    def test_capture_metadata_and_duplicate_scenario(self):
        capture = load_module("live_testing_capture", self.cv, {
            "src.T1.video_source": self.video, "src.T1.live_loop": self.loop})
        self.capture.read.return_value = (True, self.frame)
        self.cv.waitKey.side_effect = [ord("1"), ord("1"), ord("q")]
        with tempfile.TemporaryDirectory() as folder:
            result = capture.run_live_testing_capture(folder)
            with result["report_path"].open(encoding="utf-8-sig") as file:
                rows = list(csv.DictReader(file))
        self.assertEqual(result["captured"], 1)
        self.assertEqual(len(result["missing"]), 9)
        self.assertEqual(rows[0]["snapshot_id"], "T01")
        self.assertEqual(rows[0]["backend"], "MOCK")
        self.cv.imwrite.assert_called_once()
        self.capture.release.assert_called_once()


@unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV unavailable")
class RealSourceTests(unittest.TestCase):
    def test_image_directory_reads_real_pixels(self):
        import cv2
        from src.T1.video_source import VideoSource
        with tempfile.TemporaryDirectory() as folder:
            image = np.full((20, 30, 3), 120, np.uint8)
            self.assertTrue(cv2.imwrite(str(Path(folder) / "test.png"), image))
            with VideoSource(folder) as source:
                ok, frame = source.read()
                self.assertTrue(ok)
                np.testing.assert_array_equal(frame, image)
                self.assertEqual(source.read(), (False, None))
