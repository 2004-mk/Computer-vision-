# AR Word Search Solver

A classical computer vision application for detecting a printed letter grid, reading it, finding requested words and drawing solutions on live video.

## Install

From the repository root, in an activated Python virtual environment:

```bash
python -m pip install -r requirements.txt
```

For experiments and Jupyter notebooks:

```bash
python -m pip install -r experiments/requirements.txt
```

## Run

```bash
python -m ar_wordsearch --source 0 --words data/T3/fixtures/computer_vision/words.txt
```

Use a camera index, video file or image directory as the source. Press Q or Escape to exit, Space to pause, S for a snapshot, R to reset, D for debug information and M to mirror the display.

## Project layout

| Path | Purpose |
| --- | --- |
| `ar_wordsearch/` | Application entry point |
| `src/` | T1 video input and processing; T2–T5 runtime components |
| `experiments/` | Offline evaluation, fixture generation, notebook recovery and live validation |
| `notebooks/` | Course experiments and historical demonstrations |
| `tests/` | Unit and integration tests; legacy patch fixtures |
| `data/` | Input images, templates, word lists and recorded test fixtures |
| `outputs/`, `reports/` | Captured evidence, metrics and reports |

T2 grid detection, projection profiles and geometry live in `src/T2/`, used directly by the T4 production runtime. T1 video input and preprocessing retain their original module paths for the existing course notebooks. The camera backend defaults to OpenCV's automatic selection; an explicit backend can still be supplied. Do not execute historical update or patch scripts against the current runtime.

## T1 notebook

Open [notebooks/T1/T1_Video_Pipeline.ipynb](notebooks/T1/T1_Video_Pipeline.ipynb) and run its offline experiments. Optional camera capture and native GUI are disabled by default. 

## T2 notebook

Open [notebooks/T2/T2_Grid_Detection.ipynb](notebooks/T2/T2_Grid_Detection.ipynb) to inspect candidate quadrilaterals, grid rectification, projection profiles, cell maps and recorded-scenario evaluation. New exports are written to `outputs/t2/refactor/`. The original combined T1/T2 notebook and its saved results can be reconstructed from `data/T2/notebook_parts/`; see [the T2 data guide](data/T2/README.md).

## T3 notebooks

Open [Letter Recognition](notebooks/T3/01_Letter_Recognition.ipynb) and [Word Search and Orientation](notebooks/T3/02_Word_Search_and_Orientation.ipynb). The shared T3 reader uses batched Chamfer scoring and reuses the isolated glyph across quarter-turn trials. Run the optional full comparisons to generate fresh metrics separately from the historical reports.

## T4 notebook

Open [Tracking and Robustness](notebooks/T4/T4_Final_Selected_Tests.ipynb). The runtime is divided into tracking, geometry, recognition, asynchronous reading, stability, session management, search and state modules. It tries grid acquisition on an image at most 800 pixels wide, lifts the geometry to camera coordinates and uses full-resolution fallback on alternating missed attempts. An unusable optical-flow result drops the old pose; the next frame can reacquire. Periodic anchor checks retain canonical cell coordinates. The notebook records separate geometry-recovery and solution-recovery timing and supports optional live capture. The actual live FPS and accuracy have to be measured with the project's OpenCV environment.

## Run tests

```bash
python -m unittest discover -s tests/T1 -v
python -m unittest discover -s tests/T2 -v
python -m unittest discover -s tests/T3 -v
python -m unittest discover -s tests/T4 -v
python -m unittest discover -s tests/T5 -v
```

## Experiments

```bash
python -m experiments.T2.restore_t2_notebook
python -m experiments.T3.evaluate_recognition
python -m experiments.T3.evaluate_pipeline
python -m experiments.T3.evaluate_tolerant_search
python -m experiments.T5.validate_live --help
```

Existing research data and measured results are preserved. Historical repair packages, generated Python caches and IDE state are not part of this refactor branch. The original implementation and repair history remain available on `task-CV`.

See [AI_LOG.md](AI_LOG.md) for the AI-assistance record.
