from src.T2.detection import (MIN_SIDE_LENGTH_RATIO, MIN_AREA_RATIO, MAX_AREA_RATIO,
                              APPROX_EPSILON_RATIO, CELL_INSET_RATIO, MIN_CELL_INK_RATIO,
                              MAX_CELL_INK_RATIO, MIN_OCCUPIED_CELLS_RATIO, MIN_ROW_COVERAGE,
                              MIN_COLUMN_COVERAGE, find_geometric_candidates, validate_grid_content,
                              refine_corners as t2_refine_corners)
from src.T2.geometry import (calculate_quad_dimensions, calculate_cell_boundaries,
                             order_corners as rejection_order_points,
                             calculate_cell_boundaries as t2_compute_boundaries)
from src.T2.projection import (smooth_projection, fill_small_gaps, extract_projection_bands,
                               analyze_spacing, validate_grid_structure)
