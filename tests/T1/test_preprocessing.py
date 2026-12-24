import importlib.util
import math
import unittest

import numpy as np

from src.T1.image_validation import validate_image, validate_odd_size
from src.T1.metrics import calculate_psnr
from src.T1.noise_models import add_gaussian_noise, add_salt_pepper_noise


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((20, 30, 3), 127, dtype=np.uint8)

    def test_gaussian_matches_original_formula_and_seed(self):
        noise = np.random.default_rng(42).normal(0, 15, self.image.shape).astype(np.float32)
        expected = np.clip(self.image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        np.testing.assert_array_equal(add_gaussian_noise(self.image), expected)
        np.testing.assert_array_equal(self.image, 127)

    def test_salt_pepper_exact_count_and_channels(self):
        result = add_salt_pepper_noise(self.image, amount=.2, salt_ratio=.25)
        self.assertEqual(np.count_nonzero(result[:, :, 0] == 255), 30)
        self.assertEqual(np.count_nonzero(result[:, :, 0] == 0), 90)
        np.testing.assert_array_equal(result[:, :, 0], result[:, :, 1])
        np.testing.assert_array_equal(result, add_salt_pepper_noise(self.image, .2, .25))

    def test_zero_noise(self):
        np.testing.assert_array_equal(add_gaussian_noise(self.image, sigma=0), self.image)
        np.testing.assert_array_equal(add_salt_pepper_noise(self.image, amount=0), self.image)

    def test_invalid_images_and_parameters(self):
        for image in (None, np.zeros((0, 2), np.uint8), np.zeros((2, 2, 4), np.uint8)):
            with self.assertRaises(ValueError):
                validate_image(image)
        with self.assertRaises(TypeError):
            validate_image(np.zeros((2, 2), np.float32))
        with self.assertRaises(ValueError):
            validate_image(self.image, grayscale=True)
        for size in (0, 2, 4, True):
            with self.assertRaises(ValueError):
                validate_odd_size(size)
        with self.assertRaises(ValueError):
            add_gaussian_noise(self.image, sigma=-1)
        with self.assertRaises(ValueError):
            add_salt_pepper_noise(self.image, amount=1.1)

    def test_psnr(self):
        original = np.full((3, 5), 100, np.uint8)
        self.assertTrue(math.isinf(calculate_psnr(original, original)))
        self.assertAlmostEqual(calculate_psnr(original, original + 10), 20 * math.log10(25.5))
        with self.assertRaises(ValueError):
            calculate_psnr(original, original[:, :2])


@unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV unavailable")
class OpenCVPreprocessingTests(unittest.TestCase):
    def test_filters_match_opencv(self):
        import cv2
        from src.T1.image_filters import gaussian_filter, median_filter, bilateral_filter
        image = np.random.default_rng(3).integers(0, 256, (40, 50, 3), dtype=np.uint8)
        np.testing.assert_array_equal(gaussian_filter(image), cv2.GaussianBlur(image, (5, 5), 0))
        np.testing.assert_array_equal(median_filter(image), cv2.medianBlur(image, 5))
        np.testing.assert_array_equal(bilateral_filter(image), cv2.bilateralFilter(image, 9, 75, 75))

    def test_thresholds(self):
        import cv2
        from src.T1.thresholding import otsu_threshold, adaptive_gaussian_threshold
        image = np.tile(np.arange(64, dtype=np.uint8), (64, 1))
        threshold, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        actual, value = otsu_threshold(image)
        np.testing.assert_array_equal(actual, binary)
        self.assertEqual(value, threshold)
        np.testing.assert_array_equal(adaptive_gaussian_threshold(image), cv2.adaptiveThreshold(
            image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10))

    def test_motion_blur(self):
        import cv2
        from src.T1.blur_models import create_motion_blur_kernel, motion_blur
        kernel = create_motion_blur_kernel(15, 0)
        self.assertAlmostEqual(float(kernel.sum()), 1)
        self.assertEqual(np.count_nonzero(kernel), 15)
        self.assertTrue(np.all(kernel[7] > 0))
        image = np.random.default_rng(5).integers(0, 256, (30, 30), dtype=np.uint8)
        np.testing.assert_array_equal(motion_blur(image), cv2.filter2D(
            image, -1, kernel, borderType=cv2.BORDER_REFLECT101))

    def test_downscale_preserves_aspect_and_original(self):
        from src.T1.live_loop import prepare_detection_frame
        image = np.zeros((720, 1280, 3), np.uint8)
        self.assertEqual(prepare_detection_frame(image).shape, (360, 640, 3))
        self.assertEqual(image.shape, (720, 1280, 3))
        small = prepare_detection_frame(image[:100, :100])
        self.assertFalse(np.shares_memory(small, image))
