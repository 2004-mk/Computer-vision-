# AI assistance log

## Previous work

- [T3 assistance log](reports/T3/AI_LOG.md)
- [T4 assistance log](reports/T4/AI_LOG.md)

These records are preserved as supplied. The team should review them and add any missing contributions before submission.

## Refactor phase 1 — Repository organization

AI reviewed the repository tree, source modules, legacy patch tools and tests, and proposed a separate refactor branch. Accepted changes: remove historical repair packages and generated workspace files from the new branch; relocate experiment entry points; update the affected notebook imports and documented commands; retain the exact pre-patch snapshot as a test fixture; add the root setup instructions and dependency list.

No detection, recognition, tracking or rendering algorithm was rewritten in this phase. Historical datasets, results and notebook outputs are retained. The original task-CV branch is the reference for removed repair artifacts.

Verification used a local copy of the active source, tests and required fixtures before and after the structural changes: 90 T5 tests and 9 T3 fixture/exact-search tests passed in both runs. Twelve T5 tests were skipped because OpenCV was not installed in the verification environment. Python compilation and the application, notebook-restore and live-validation help commands passed. Full OpenCV and live-camera verification remains outstanding.

The team is responsible for understanding and reviewing all submitted changes.

## Refactor phase 2 — T1 video and preprocessing

AI rewrote the T1 source reader, laboratory live loop, ten-scenario capture utility, image filters, noise models, thresholding and PSNR calculation. Accepted: reuse a common image validator, use direct OpenCV calls, preserve public function names and notebook import paths, omit code comments and docstrings, select an automatic camera backend by default while supporting explicit backend selection, report the actual capture backend and exclude pause gaps from instantaneous FPS samples. Existing experiment data and the T2–T5 production algorithms were not changed.

Verification: 11 T1 tests passed (including mock video, image-folder, capture and pause controls, and real NumPy calculations); 5 OpenCV-dependent T1 tests were skipped. The previous regression subset passed unchanged (90 T5 tests, 9 T3 tests; 12 T5 tests skipped). Python compilation and the application help command passed. Camera performance and all OpenCV-dependent behavior require testing in the team's actual environment.

### Phase 2 — notebook completion

The original 17 MB notebook combined T1 and T2. AI reviewed its source sections and historical reports, then wrote a self-contained T1 notebook in notebooks/T1. Accepted: reuse the rewritten T1 modules, retain the original noise/filter and motion parameters, compare filtering on labeled T3 crops, add optional live/video input, save new results in a timestamped directory, and remove stale notebook execution outputs and absolute machine paths from the rewritten notebook. The combined historical notebook is preserved byte for byte under notebooks/T2/T1_T2_Legacy.ipynb, with T2 reserved for phase 3. No historical metrics or snapshots were altered.

Validation: 12 T1 tests passed and 5 OpenCV-dependent tests were skipped. The new notebook JSON and all code cells were checked statically; the repository contains all its required input files. OpenCV and Jupyter execution were unavailable in the verification environment, so no fresh experimental results or camera success are claimed.

## Refactor phase 3 — T2 grid detection and perspective geometry

AI consolidated the duplicated T2 detector into src/T2/detection.py, projection.py and geometry.py. The T4 runtime imports the shared implementation directly, and T3 reuses the eight-direction neighbor map. Accepted: keep the original adaptive-threshold, contour, size, spacing and occupancy criteria, preserve square rectification and full-resolution fallback, handle ambiguous corner ordering, and retain a short compatibility module for historical notebook references. No T3 recognition or T4 tracking algorithm was rewritten.

The independent T2 notebook now uses the shared detector and includes recorded-scene and labeled-sheet evaluation, geometric and projection visualizations, cell and neighbor exports, and negative examples. New outputs use timestamped folders under outputs/t2/refactor. The legacy combined notebook is removed from the active notebook directory; its original bytes remain in the compressed archive and original branch. No recorded evidence or metrics were overwritten.

Verification: Python compilation and the notebook restore help command passed. T2: 9 tests passed, 3 skipped. T1: 12 passed, 5 skipped. T3 fixture/exact-search subset: 9 passed. T5: 90 passed, 12 skipped. The notebook JSON and code cells were checked statically, and required input paths were verified in the repository. OpenCV is not installed here; actual image detection, full notebook execution, T4 integration and camera performance remain to be verified. No new detection accuracy or timing measurements are claimed.

## Refactor phase 4 — T3 recognition and search

AI rewrote the T3 reader, orientation trials and T2 bridge, preserving the four-font bank, Otsu/Chamfer scoring formula, exact-match orientation rule and conservative tolerant-search policy. Accepted: batch symmetric Chamfer arithmetic in groups of 32 using cached template matrices, isolate each central Otsu component once across four quarter-turn trials, retain input-grid coordinates without rotating the grid layout for internal search, and share in-memory cell extraction with T4. Remove comments and docstrings from the active T3 source. Both T3 notebooks were rewritten to use the current code, with optional extended evaluations and separate output folders. Historical data, fonts, reports and measured metrics were not altered.

Validation: 17 focused Python tests passed (7 exact search, 7 tolerant search, 1 orientation path-coordinate test and 2 batch mathematics/cancellation tests using synthetic data and mocked matrix multiplication). Both notebook JSON files and their code cells were checked statically. OpenCV is unavailable here; actual OCR accuracy, runtime speed and numeric near-tie or component-tie behavior need verification against the recorded development and holdout images. No new measured speedup or accuracy is claimed.
