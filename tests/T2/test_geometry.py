import itertools
import unittest

import numpy as np

from src.T2.geometry import (build_neighbor_map, build_cell_map, calculate_cell_boundaries,
                              calculate_quad_dimensions, convex_quad, order_corners,
                              project_points, validate_t2_geometry)
from src.T2.projection import (analyze_spacing, extract_projection_bands, fill_small_gaps,
                                projection_centers, validate_grid_structure)


def grid_geometry(size=8):
    limits = np.linspace(0, 80, size + 1)
    centers = (limits[:-1] + limits[1:]) / 2
    corners = np.array([[0, 0], [80, 0], [80, 80], [0, 80]], np.float32)
    matrix = np.array([[1., 0, -10], [0, 1, -20], [0, 0, 1]])
    return dict(homography_matrix=matrix, inverse_homography_matrix=np.linalg.inv(matrix),
                source_points=corners + [10, 20], destination_points=corners,
                row_centers=centers, column_centers=centers, row_boundaries=limits,
                column_boundaries=limits, grid_rows=size, grid_columns=size,
                warp_width=81, warp_height=81)


class GeometryTests(unittest.TestCase):
    def test_corner_order_all_permutations(self):
        points = np.array([[10, 20], [100, 25], [90, 110], [15, 105]], np.float32)
        for perm in itertools.permutations(points):
            np.testing.assert_array_equal(order_corners(perm), points)
        self.assertTrue(convex_quad(points))
        self.assertEqual(calculate_quad_dimensions(np.array([[0, 0], [100, 0], [100, 80], [0, 80]])),
                         (100, 80))

    def test_diamond_corner_order(self):
        points = np.array([[50, 0], [100, 50], [50, 100], [0, 50]], np.float32)
        for perm in itertools.permutations(points):
            ordered = order_corners(perm)
            np.testing.assert_array_equal(ordered, points)
            self.assertTrue(convex_quad(ordered))

    def test_bad_corners_and_boundaries(self):
        with self.assertRaises(ValueError):
            order_corners(np.zeros((4, 2)))
        self.assertFalse(convex_quad([[0, 0], [80, 80], [80, 0], [0, 80]]))
        with self.assertRaises(ValueError):
            calculate_cell_boundaries([15, 10], 50)
        np.testing.assert_array_equal(calculate_cell_boundaries([5, 15, 25], 31), [0, 10, 20, 30])

    def test_geometry_and_inverse_rejection(self):
        geometry = grid_geometry()
        checks, error = validate_t2_geometry(geometry)
        self.assertTrue(all(checks.values()))
        self.assertAlmostEqual(error, 0)
        geometry["inverse_homography_matrix"] = np.eye(3)
        checks, _ = validate_t2_geometry(geometry)
        self.assertFalse(checks["Homography Inverse Consistency"])
        geometry["row_boundaries"][1] = -1
        checks, _ = validate_t2_geometry(geometry)
        self.assertFalse(checks["Increasing Row Boundaries"])

    def test_neighbors_and_projection_to_original(self):
        geometry = grid_geometry()
        cell_map = build_cell_map(geometry)
        self.assertEqual(len(cell_map), 64)
        self.assertEqual(len(cell_map[0, 0]["neighbors"]), 3)
        self.assertEqual(len(cell_map[0, 3]["neighbors"]), 5)
        self.assertEqual(len(cell_map[3, 3]["neighbors"]), 8)
        np.testing.assert_allclose(cell_map[0, 0]["center_image"], [15, 25])
        np.testing.assert_allclose(cell_map[0, 0]["polygon_image"],
                                   [[10, 20], [20, 20], [20, 30], [10, 30]])
        from src.T3.fixtures import build_neighbor_map as t3_neighbors
        self.assertEqual(t3_neighbors(8, 8), build_neighbor_map(8, 8))
        with self.assertRaises(ValueError):
            project_points(np.array([[0, 0]]), np.zeros((3, 3)))


class ProjectionTests(unittest.TestCase):
    def test_fill_only_bounded_short_gaps(self):
        mask = [False, True, False, True, False, False, False, True, False]
        self.assertEqual(fill_small_gaps(mask, 1).tolist(),
                         [False, True, True, True, False, False, False, True, False])

    def test_bands_and_blank(self):
        profile = np.zeros(80)
        profile[10:20] = profile[30:40] = 100
        _, _, bands = extract_projection_bands(profile, smoothing_window=1, max_gap=0)
        self.assertEqual(bands, [(10, 20), (30, 40)])
        _, mask, bands = extract_projection_bands(np.zeros(50))
        self.assertFalse(mask.any())
        self.assertEqual(bands, [])

    def test_grid_size_unknown_and_irregular(self):
        for size in (8, 10, 12, 16):
            ink = np.zeros((size * 30, size * 30), np.uint8)
            for row in range(size):
                for col in range(size):
                    ink[row*30+9:row*30+21, col*30+9:col*30+21] = 1
            r, c = projection_centers(ink)
            self.assertEqual((len(r), len(c)), (size, size))
            self.assertTrue(validate_grid_structure(r, c)["valid"])
        self.assertFalse(analyze_spacing([0, 10, 11, 30])["valid"])
        self.assertFalse(validate_grid_structure(np.arange(7), np.arange(7))["valid"])
