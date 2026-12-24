# T4 to T5 Handover

## Project
Real-Time AR Word Search Solver

## Runtime
T4StatefulRuntime

## Input
- OpenCV BGR frame
- Resolution: 1280 x 720
- Word list: H_WORDS

## Runtime Usage

    with T4StatefulRuntime(H_WORDS) as runtime:
        output = runtime.update(frame)

## Rendering Gate

    can_render = (
        output.state == 'TRACK'
        and output.geometry_valid
        and output.tracking_good
        and output.frame_stable
        and output.solution_valid
    )

## Geometry

Use output.geometry for grid boundaries,
homography and inverse homography.

Available geometry fields:

- corners
- homography_matrix
- inverse_homography_matrix
- grid_rows
- grid_columns
- row_boundaries
- column_boundaries

## Solution

Use output.solution and output.matrix.
Do not render stale solutions after tracking
loss or puzzle replacement.

## State Machine

- SEARCH: Search for the puzzle.
- LOCK: Confirm stable tracking.
- READ: Obtain a stable character matrix.
- TRACK: Track and provide a valid solution.
- LOST: Hide the solution and recover.

## T4 Responsibilities

- Optical flow tracking.
- Homography estimation.
- State management.
- Temporal recognition.
- Conditional word search.
- Tracking loss and recovery.

## T5 Responsibilities

- AR visualization.
- Inverse perspective projection.
- Overlay smoothing.
- Status display.
- Occlusion-aware rendering.
- Final application integration.

## Performance

- Static FPS: 22.42
- Static solution availability: 99.11%
- Static full detection rate: 0.00%

## Known Limitations
- Live character accuracy is orientation-sensitive.
- Minimum cell size with a fresh correct reading requires additional verification.
- Maximum physical tilt angle is not calibrated.
- Replacement solution availability alone does not prove correctness of the new matrix.
- Automatic occlusion estimation is not fully integrated into the final live runtime.
- Short-term solution retention is bounded and must not be interpreted as a fresh reading.
- Standalone runtime packaging and import validation remain pending.
