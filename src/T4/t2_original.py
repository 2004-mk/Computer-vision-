import cv2

import numpy as np

MIN_SIDE_LENGTH_RATIO = 0.12

MIN_AREA_RATIO = 0.008

MAX_AREA_RATIO = 0.9

APPROX_EPSILON_RATIO = 0.02

CELL_INSET_RATIO = 0.15

MIN_CELL_INK_RATIO = 0.008

MAX_CELL_INK_RATIO = 0.45

MIN_OCCUPIED_CELLS_RATIO = 0.8

MIN_ROW_COVERAGE = 0.75

MIN_COLUMN_COVERAGE = 0.75

def calculate_quad_dimensions(points):

    top_left, top_right, bottom_right, bottom_left = points

    top_width = np.linalg.norm(
        top_right - top_left
    )

    bottom_width = np.linalg.norm(
        bottom_right - bottom_left
    )

    left_height = np.linalg.norm(
        bottom_left - top_left
    )

    right_height = np.linalg.norm(
        bottom_right - top_right
    )

    output_width = int(
        round((top_width + bottom_width) / 2)
    )

    output_height = int(
        round((left_height + right_height) / 2)
    )

    return output_width, output_height

def smooth_projection(profile, window_size=7):
    """
    Smooth a 1D projection using a moving average.
    """

    if window_size < 1:
        raise ValueError("window_size must be positive.")

    kernel = np.ones(
        window_size,
        dtype=np.float32
    ) / window_size

    return np.convolve(
        profile.astype(np.float32),
        kernel,
        mode="same"
    )

def fill_small_gaps(mask, max_gap=8):
    """
    Fill short inactive gaps between active regions.
    """

    mask = mask.astype(bool).copy()

    index = 0
    length = len(mask)

    while index < length:

        if mask[index]:
            index += 1
            continue

        gap_start = index

        while index < length and not mask[index]:
            index += 1

        gap_end = index
        gap_length = gap_end - gap_start

        # Fill only bounded gaps that are sufficiently short.
        bounded_gap = (
            gap_start > 0
            and gap_end < length
            and mask[gap_start - 1]
            and mask[gap_end]
        )

        if bounded_gap and gap_length <= max_gap:
            mask[gap_start:gap_end] = True

    return mask

def extract_projection_bands(
    profile,
    threshold_ratio=0.18,
    smoothing_window=7,
    max_gap=8,
    min_band_width=8
):
    """
    Extract continuous active bands from a projection profile.

    Returns:
        smoothed_profile
        binary_mask
        bands: list of (start, end) intervals
    """

    if len(profile) == 0:
        raise ValueError("Projection profile is empty.")

    # 1. Smooth projection
    smoothed = smooth_projection(
        profile,
        window_size=smoothing_window
    )

    # 2. Calculate relative threshold
    threshold = (
        threshold_ratio * float(np.max(smoothed))
    )

    # 3. Identify active positions
    active_mask = smoothed >= threshold

    # 4. Fill short gaps
    active_mask = fill_small_gaps(
        active_mask,
        max_gap=max_gap
    )

    # 5. Extract continuous intervals
    padded_mask = np.pad(
        active_mask.astype(np.int8),
        (1, 1),
        mode="constant"
    )

    changes = np.diff(padded_mask)

    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    bands = []

    for start, end in zip(starts, ends):

        band_width = end - start

        if band_width >= min_band_width:
            bands.append((int(start), int(end)))

    return smoothed, active_mask, bands

def analyze_spacing(centers, max_cv=0.12, max_deviation=0.25):
    """
    Analyze the regularity of distances between band centers.
    """

    centers = np.asarray(
        centers,
        dtype=np.float64
    )

    if len(centers) < 2:
        return {
            "valid": False,
            "mean_spacing": None,
            "std_spacing": None,
            "cv": None,
            "max_deviation": None,
            "distances": np.array([])
        }

    distances = np.diff(centers)

    if np.any(distances <= 0):
        return {
            "valid": False,
            "mean_spacing": None,
            "std_spacing": None,
            "cv": None,
            "max_deviation": None,
            "distances": distances
        }

    mean_spacing = float(np.mean(distances))

    std_spacing = float(np.std(distances))

    cv = std_spacing / mean_spacing

    max_relative_deviation = float(
        np.max(
            np.abs(distances - mean_spacing)
        ) / mean_spacing
    )

    spacing_valid = (
        cv <= max_cv
        and max_relative_deviation <= max_deviation
    )

    return {
        "valid": spacing_valid,
        "mean_spacing": mean_spacing,
        "std_spacing": std_spacing,
        "cv": float(cv),
        "max_deviation": max_relative_deviation,
        "distances": distances
    }

def validate_grid_structure(
    row_centers,
    column_centers,
    min_cells=8,
    max_cells=16,
    max_cv=0.12,
    max_deviation=0.25
):
    """
    Validate grid dimensions and spacing regularity.
    """

    detected_rows = len(row_centers)
    detected_columns = len(column_centers)

    # Check permitted grid dimensions
    rows_valid = (
        min_cells <= detected_rows <= max_cells
    )

    columns_valid = (
        min_cells <= detected_columns <= max_cells
    )

    # Check row spacing
    row_spacing = analyze_spacing(
        row_centers,
        max_cv,
        max_deviation
    )

    # Check column spacing
    column_spacing = analyze_spacing(
        column_centers,
        max_cv,
        max_deviation
    )

    # Final structural validation
    grid_valid = (
        rows_valid
        and columns_valid
        and row_spacing["valid"]
        and column_spacing["valid"]
    )

    return {
        "valid": grid_valid,
        "rows": detected_rows,
        "columns": detected_columns,
        "rows_valid": rows_valid,
        "columns_valid": columns_valid,
        "row_spacing": row_spacing,
        "column_spacing": column_spacing
    }

def calculate_cell_boundaries(centers, image_limit):
    """
    Calculate cell boundaries from ordered cell centers.

    Returns:
        Array containing N+1 boundaries for N centers.
    """

    centers = np.asarray(
        centers,
        dtype=np.float64
    )

    if len(centers) < 2:
        raise ValueError(
            "At least two centers are required."
        )

    if not np.all(np.diff(centers) > 0):
        raise ValueError(
            "Centers must be strictly increasing."
        )

    # Midpoints between neighboring centers
    internal_boundaries = (
        centers[:-1] + centers[1:]
    ) / 2.0

    # Extrapolate the first boundary
    first_spacing = centers[1] - centers[0]

    first_boundary = (
        centers[0] - first_spacing / 2.0
    )

    # Extrapolate the last boundary
    last_spacing = centers[-1] - centers[-2]

    last_boundary = (
        centers[-1] + last_spacing / 2.0
    )

    boundaries = np.concatenate([
        [first_boundary],
        internal_boundaries,
        [last_boundary]
    ])

    # Keep coordinates inside the image
    boundaries = np.clip(
        boundaries,
        0,
        image_limit - 1
    )

    return boundaries

def find_geometric_candidates(image):

    image_height, image_width = image.shape[:2]
    image_area = image_height * image_width

    min_side_length = int(
        MIN_SIDE_LENGTH_RATIO * min(image_height, image_width)
    )

    # Convert image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply adaptive thresholding
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        10
    )

    # Invert so dark structures become foreground
    inverted_binary = cv2.bitwise_not(binary)

    # Extract contours
    contours, _ = cv2.findContours(
        inverted_binary,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    counts = {
        "raw_contours": len(contours),
        "area_pass": 0,
        "four_corner_pass": 0,
        "convex_pass": 0,
        "final_candidates": 0
    }

    candidates = []

    for contour_index, contour in enumerate(contours):

        contour_area = cv2.contourArea(contour)
        area_ratio = contour_area / image_area

        # Step 1: Filter by area
        if not (MIN_AREA_RATIO <= area_ratio <= MAX_AREA_RATIO):
            continue

        counts["area_pass"] += 1

        # Step 2: Approximate contour polygon
        perimeter = cv2.arcLength(contour, True)

        if perimeter == 0:
            continue

        epsilon = APPROX_EPSILON_RATIO * perimeter

        approx = cv2.approxPolyDP(
            contour,
            epsilon,
            True
        )

        if len(approx) != 4:
            continue

        counts["four_corner_pass"] += 1

        # Step 3: Require convex quadrilateral
        if not cv2.isContourConvex(approx):
            continue

        counts["convex_pass"] += 1

        # Step 4: Check minimum side length
        points = approx.reshape(4, 2).astype(np.float32)

        side_lengths = []

        for i in range(4):
            p1 = points[i]
            p2 = points[(i + 1) % 4]

            side_length = np.linalg.norm(p2 - p1)
            side_lengths.append(side_length)

        if min(side_lengths) < min_side_length:
            continue

        counts["final_candidates"] += 1

        candidates.append({
            "contour_index": contour_index,
            "area": contour_area,
            "area_ratio": area_ratio,
            "corners": points,
            "side_lengths": side_lengths
        })

    # Sort candidates by area, largest first
    candidates.sort(
        key=lambda candidate: candidate["area"],
        reverse=True
    )

    return counts, candidates

def rejection_order_points(points):

    points = np.asarray(
        points,
        dtype=np.float32
    ).reshape(4, 2)

    ordered = np.zeros(
        (4, 2),
        dtype=np.float32
    )

    sums = points.sum(axis=1)

    differences = np.diff(
        points,
        axis=1
    ).ravel()

    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]

    ordered[1] = points[np.argmin(differences)]
    ordered[3] = points[np.argmax(differences)]

    return ordered

def validate_grid_content(candidate, binary_image):
    """
    Evaluate a quadrilateral using grid structure
    and cell-level ink occupancy.
    """

    # 3.1 Order source corners
    source_points = rejection_order_points(
        candidate["corners"]
    )

    tl, tr, br, bl = source_points

    # 3.2 Estimate output dimensions
    top_width = np.linalg.norm(tr - tl)
    bottom_width = np.linalg.norm(br - bl)

    left_height = np.linalg.norm(bl - tl)
    right_height = np.linalg.norm(br - tr)

    warp_width = int(round(
        (top_width + bottom_width) / 2
    ))

    warp_height = int(round(
        (left_height + right_height) / 2
    ))

    if min(warp_width, warp_height) < 100:
        return {
            "accepted": False,
            "reason": "Candidate too small"
        }

    # 3.3 Create destination points
    destination_points = np.array(
        [
            [0, 0],
            [warp_width - 1, 0],
            [warp_width - 1, warp_height - 1],
            [0, warp_height - 1]
        ],
        dtype=np.float32
    )

    # 3.4 Calculate perspective transformation
    H = cv2.getPerspectiveTransform(
        source_points,
        destination_points
    )

    # 3.5 Warp binary image
    warped = cv2.warpPerspective(
        binary_image,
        H,
        (warp_width, warp_height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255
    )

    # 3.6 Remove frame borders
    margin_x = int(warp_width * 0.035)
    margin_y = int(warp_height * 0.035)

    region = warped[
        margin_y:warp_height - margin_y,
        margin_x:warp_width - margin_x
    ].copy()

    if region.size == 0:
        return {
            "accepted": False,
            "reason": "Empty analysis region"
        }

    # 3.7 Create ink mask
    ink_mask = (
        region < 128
    ).astype(np.uint8)

    # 3.8 Calculate projections
    horizontal_projection = np.sum(
        ink_mask,
        axis=1
    )

    vertical_projection = np.sum(
        ink_mask,
        axis=0
    )

    # 3.9 Dynamic projection parameters
    h_window = max(
        3,
        round(len(horizontal_projection) * 0.013)
    )

    v_window = max(
        3,
        round(len(vertical_projection) * 0.013)
    )

    h_gap = max(
        3,
        round(len(horizontal_projection) * 0.016)
    )

    v_gap = max(
        3,
        round(len(vertical_projection) * 0.016)
    )

    # 3.10 Detect row bands
    _, _, row_bands = extract_projection_bands(
        horizontal_projection,
        threshold_ratio=0.18,
        smoothing_window=h_window,
        max_gap=h_gap,
        min_band_width=max(
            4,
            round(len(horizontal_projection) * 0.012)
        )
    )

    # 3.11 Detect column bands
    _, _, column_bands = extract_projection_bands(
        vertical_projection,
        threshold_ratio=0.18,
        smoothing_window=v_window,
        max_gap=v_gap,
        min_band_width=max(
            4,
            round(len(vertical_projection) * 0.012)
        )
    )

    # 3.12 Calculate band centers
    row_centers = np.array(
        [(start + end - 1) / 2 for start, end in row_bands],
        dtype=np.float32
    )

    column_centers = np.array(
        [(start + end - 1) / 2 for start, end in column_bands],
        dtype=np.float32
    )

    # 3.13 Validate grid dimensions and spacing
    grid_validation = validate_grid_structure(
        row_centers,
        column_centers,
        min_cells=8,
        max_cells=16,
        max_cv=0.12,
        max_deviation=0.25
    )

    detected_rows = len(row_centers)
    detected_columns = len(column_centers)

    result = {
        "accepted": False,
        "warp": warped,
        "analysis_region": region,
        "grid_size": (
            detected_rows,
            detected_columns
        ),
        "grid_validation": grid_validation
    }

    if not grid_validation["valid"]:
        result["reason"] = "Grid structure is irregular"
        return result

    # --------------------------------------
    # 4. Calculate cell boundaries
    # --------------------------------------

    row_boundaries = calculate_cell_boundaries(
        row_centers,
        region.shape[0]
    )

    column_boundaries = calculate_cell_boundaries(
        column_centers,
        region.shape[1]
    )

    # --------------------------------------
    # 5. Calculate per-cell ink ratios
    # --------------------------------------

    cell_ink_ratios = np.zeros(
        (detected_rows, detected_columns),
        dtype=np.float32
    )

    for row in range(detected_rows):

        for col in range(detected_columns):

            y1 = float(row_boundaries[row])
            y2 = float(row_boundaries[row + 1])

            x1 = float(column_boundaries[col])
            x2 = float(column_boundaries[col + 1])

            cell_width = x2 - x1
            cell_height = y2 - y1

            # Exclude margins inside the cell
            inset_x = cell_width * CELL_INSET_RATIO
            inset_y = cell_height * CELL_INSET_RATIO

            x_start = int(np.ceil(x1 + inset_x))
            x_end = int(np.floor(x2 - inset_x))

            y_start = int(np.ceil(y1 + inset_y))
            y_end = int(np.floor(y2 - inset_y))

            patch = ink_mask[
                y_start:y_end,
                x_start:x_end
            ]

            if patch.size == 0:
                continue

            cell_ink_ratios[row, col] = (
                np.count_nonzero(patch) / patch.size
            )

    # --------------------------------------
    # 6. Identify occupied cells
    # --------------------------------------

    occupied_cells = (
        (cell_ink_ratios >= MIN_CELL_INK_RATIO)
        &
        (cell_ink_ratios <= MAX_CELL_INK_RATIO)
    )

    occupied_ratio = float(
        np.mean(occupied_cells)
    )

    # --------------------------------------
    # 7. Calculate row coverage
    # --------------------------------------

    row_coverage = np.mean(
        occupied_cells,
        axis=1
    )

    mean_row_coverage = float(
        np.mean(row_coverage)
    )

    minimum_row_coverage = float(
        np.min(row_coverage)
    )

    # --------------------------------------
    # 8. Calculate column coverage
    # --------------------------------------

    column_coverage = np.mean(
        occupied_cells,
        axis=0
    )

    mean_column_coverage = float(
        np.mean(column_coverage)
    )

    minimum_column_coverage = float(
        np.min(column_coverage)
    )

    # --------------------------------------
    # 9. Final content validation
    # --------------------------------------

    occupancy_valid = (
        occupied_ratio >= MIN_OCCUPIED_CELLS_RATIO
    )

    rows_content_valid = (
        mean_row_coverage >= MIN_ROW_COVERAGE
        and minimum_row_coverage >= 0.50
    )

    columns_content_valid = (
        mean_column_coverage >= MIN_COLUMN_COVERAGE
        and minimum_column_coverage >= 0.50
    )

    content_accepted = (
        occupancy_valid
        and rows_content_valid
        and columns_content_valid
    )

    result.update({

        "cell_ink_ratios": cell_ink_ratios,

        "occupied_cells": occupied_cells,

        "occupied_cells_ratio": occupied_ratio,

        "row_coverage": row_coverage,

        "column_coverage": column_coverage,

        "mean_row_coverage": mean_row_coverage,

        "mean_column_coverage": mean_column_coverage,

        "minimum_row_coverage": minimum_row_coverage,

        "minimum_column_coverage": minimum_column_coverage,

        "occupancy_valid": occupancy_valid,

        "rows_content_valid": rows_content_valid,

        "columns_content_valid": columns_content_valid,

        "accepted": content_accepted,

        "reason": (
            "Grid content accepted"
            if content_accepted
            else "Insufficient grid content"
        )
    })

    return result

def t2_compute_boundaries(centers, image_limit):
    """
    Calculate N+1 cell boundaries from N ordered centers.
    """

    centers = np.asarray(
        centers,
        dtype=np.float64
    )

    if len(centers) < 2:
        raise ValueError("At least two centers are required.")

    if not np.all(np.diff(centers) > 0):
        raise ValueError("Centers must be strictly increasing.")

    internal = (
        centers[:-1] + centers[1:]
    ) / 2.0

    first = centers[0] - (
        centers[1] - centers[0]
    ) / 2.0

    last = centers[-1] + (
        centers[-1] - centers[-2]
    ) / 2.0

    boundaries = np.concatenate([
        [first],
        internal,
        [last]
    ])

    return np.clip(
        boundaries,
        0,
        image_limit - 1
    )

def t2_refine_corners(image, corners):
    """
    Refine corners and reject implausible sub-pixel movements.
    """

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    initial = np.asarray(
        corners,
        dtype=np.float32
    ).reshape(4, 1, 2)

    criteria = (
        cv2.TERM_CRITERIA_EPS
        + cv2.TERM_CRITERIA_MAX_ITER,
        50,
        0.001
    )

    try:

        refined = cv2.cornerSubPix(
            gray,
            initial.copy(),
            winSize=(5, 5),
            zeroZone=(-1, -1),
            criteria=criteria
        )

        refined = refined.reshape(4, 2)

        original = initial.reshape(4, 2)

        movement = np.linalg.norm(
            refined - original,
            axis=1
        )

        height, width = gray.shape

        in_bounds = np.all(
            (refined[:, 0] >= 0)
            & (refined[:, 0] < width)
            & (refined[:, 1] >= 0)
            & (refined[:, 1] < height)
        )

        convex = cv2.isContourConvex(
            np.round(refined).astype(np.int32)
        )

        # Avoid accepting large or unstable corner movements.
        refinement_valid = (
            in_bounds
            and convex
            and np.max(movement) <= 3.0
        )

        if refinement_valid:
            return refined, True, movement

        return original, False, movement

    except cv2.error:

        return (
            initial.reshape(4, 2),
            False,
            np.zeros(4, dtype=np.float32)
        )