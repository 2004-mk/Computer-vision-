# AR Word Search Solver

A classical computer vision application that detects a printed letter grid, reads its letters, finds requested words and draws the solutions on live video.

## Start on Windows with Camo Studio

Install Git, Python 3.12 (64-bit), Camo Studio on Windows and Camo Camera on the phone. Connect the phone with USB or the supported wireless connection, select the phone in Studio, and confirm the live preview. Leave Studio running. Use a landscape camera image, with the entire printed grid visible.

In PowerShell:

```powershell
git clone --branch task-CV-refactor --single-branch https://github.com/malaz-3301/CV-1.git
cd CV-1
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ar_wordsearch --list-cameras --camera-backend dshow
```

Preview a candidate index before recognition; replace 1 with the number that displays the Camo feed:

```powershell
.\.venv\Scripts\python.exe -m ar_wordsearch --preview-camera 1 --camera-backend dshow
```

Close the preview with Q or Esc, then run the solver:

```powershell
.\.venv\Scripts\python.exe -m ar_wordsearch --source 1 --camera-backend dshow --width 1280 --height 720 --words data/T3/fixtures/computer_vision/words.txt
```

If DirectShow cannot open Camo, repeat discovery and preview with `--camera-backend auto` or `msmf`. Camera indices may differ across backends. Check Windows desktop camera permissions and close other applications using the feed. A different printed puzzle requires its own plain text file with one A–Z target word per line. Start with a clear, well-lit, focused grid.

Q/Esc exits; R resets; D toggles debug information; M mirrors the display only; Space pauses; S saves a raw snapshot. The application writes measured frame statistics to `outputs/t5/live_*.csv`. It also accepts a recorded video file or a directory of still images with `--source`.

During READ, `PARTIAL_VERIFIED` displays exact words supported by three consecutive temporal consensuses even if a few cells are unread. Gray words are pending (not yet confirmed), not declared missing. The final complete solution still requires every cell to be read and stabilized. In debug CSV, `partial_known_cells` and `partial_found_words` describe the partial preview.

## Pipeline

| Stage | Implementation |
| --- | --- |
| T1 | Video source, frame validation, lighting/noise/filtering and capture utilities |
| T2 | Grid detection, geometric correction, cell segmentation and neighbors |
| T3 | Template-based letter recognition and eight-direction word search |
| T4 | State machine, reduced-resolution acquisition with full-resolution fallback, optical-flow tracking, asynchronous recognition, stable voting and solution cache |
| T5 | Session identity verification, cached overlays, perspective projection, adaptive pose smoothing, occlusion handling, fast recovery and live status |

The application entry point is `ar_wordsearch/`. The active runtime is in `src/`; T1 through T5 are organized as packages under `src/T1` through `src/T5`. `notebooks/T1` through `notebooks/T5` demonstrate the shared implementations. `experiments/` contains evaluation and live validation tools. `tests/` contains focused unit and integration tests; historical patch scripts are isolated under `tests/fixtures/legacy/` and are not runtime dependencies. `data/`, `outputs/` and `reports/` preserve original inputs, measured evidence and reports.

The refactor keeps classical computer vision. Recovering a previous puzzle requires both geometrical and image identity checks; a different or uncertain grid must be read again. It does not assume the previous solution is correct after tracking is lost. The motion-continuity follow-up checks marginal LK estimates against an independent T2 anchor and aligned appearance, prepares recovery references in the background, and restores verified overlays during reacquisition without waiting for new OCR. Live CSV fields `recovery_prepare_ms` and `overlay_build_ms` distinguish background reference preparation from overlay construction.

## Notebooks

```powershell
.\.venv\Scripts\python.exe -m pip install -r experiments/requirements.txt
.\.venv\Scripts\python.exe -m jupyter notebook
```

Open the respective task notebook. The T5 offline notebooks use saved calibration and ground truth only for isolated rendering experiments; the integrated and live notebooks run the actual recognition pipeline. The live notebook requires opt-in to access the camera.

## Focused tests and live validation

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests/T1 -v
.\.venv\Scripts\python.exe -m unittest discover -s tests/T3 -v
.\.venv\Scripts\python.exe -m unittest discover -s tests/T4 -v
.\.venv\Scripts\python.exe -m unittest discover -s tests/T5 -v
.\.venv\Scripts\python.exe -m experiments.T5.validate_live --source 1 --camera-backend dshow --scenario loss_recovery --seconds 20
```

Use `--help` for all scenarios and for independent annotations and summaries. Existing benchmark results describe the original experiments, not measured performance of this refactor. The 15 FPS target and reacquisition latency need validation on the actual Camo feed.

See [AI_LOG.md](AI_LOG.md) for the AI-assistance record. The original implementation remains on `task-CV`.
