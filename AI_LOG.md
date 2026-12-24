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

## Refactor phase 5 — T4 tracking and robustness

AI separated the T4 runtime into tracking, fast_detection, geometry, recognition, async_recognition, stability, session, search, state and settings modules. The single stateful application runtime retains its previous public names and T5 output contract. Replaced duplicated runtime update paths with the stateful implementation, retained the existing LK/RANSAC quality thresholds, stable-reading and new-puzzle confirmation rules, and exact-only live word cache. T3 experiment scripts were also cleaned; the tolerant-search calibration uses the shared batch reader.

Accepted performance changes: try T2 on a frame no wider than 800 pixels, lift the accepted corners, homographies and cell boundaries back to camera coordinates and optionally refine corners on the original frame; alternate with the full-resolution detector after missed search attempts. Retry searching every two frames and begin reacquisition on the frame immediately after invalid optical flow rather than retrying stale tracking points three times. Periodic anchors normally use the fast path, with bounded full-resolution fallback after repeated anchor misses. Restrict blur measurement to the grid region, avoid copying previous grayscale images into the public geometry or worker job, vectorize cell visibility and voting, share T3 extraction and cached template features, reuse the winning orientation's candidates instead of reading them a fifth time, batch subsequent readings and cooperatively cancel obsolete jobs. Preserve orientation only during a short gap whose rectified identity must be verified before reading resumes; stale-generation results are always rejected. These design changes target computation and recovery latency; no numerical speedup is claimed without real frames.

The 614-cell T4 notebook was replaced in place by a short notebook using the active runtime, with geometry, tracking, rejection/recovery, lighting, occlusion, voting, replacement, asynchronous, and optional live experiments. Existing source and measured evidence remain on task-CV and under outputs/T4. The obsolete T2 compatibility module is removed. Two T5 notebook cells were adjusted to read the split T4 interface and stop applying the old text-based runtime patch; the T5 implementation is not rewritten in this phase.

Focused verification: five T4 tests passed (noninteger geometry lifting, visibility and consensus equivalence, reuse of winning candidates, cancelled generation rejection, immediate retry with mocked flow). A mocked runtime-interface smoke check and Python compilation passed. The T3 and T4 notebook code cells were parsed statically. OpenCV and actual camera testing remain unavailable here. The faster reduced-resolution acquisition may miss small or difficult grids on its first pass and the fallback remains synchronous; immediate loss handling can also lead to more reacquisitions on marginal videos. Live detection accuracy, geometry and solution recovery latency, and 15 FPS target must be measured in the real environment. The full regression suite was deliberately not run at the user's request.

## Refactor phase 6 — T5 application and AR

AI cleaned the T5 runtime and notebooks, retained its conservative session and puzzle identity checks, pose smoothing, occlusion handling and ROI projection. Accepted optimizations: cache immutable overlay validation and clean occlusion masks, cache reference tone statistics, warp the native camera pixels before converting the small aligned occlusion image to float32, avoid an unnecessary frame copy, reuse the ORB extractor with input limited to 960 pixels across and map features to full-resolution coordinates. Reset also clears the detector retry counter. No stale overlay is accepted on feature match alone; the geometric and cell identity checks remain. Rejected unconditional cache reuse and unverified guesses of puzzle identity. Resizing can lose useful features on small puzzles, and the native image warp may round differently near occlusion thresholds; real-camera verification is required.

All eleven original T5 notebooks were rewritten in place to call the shared runtime. Offline rendering notebooks explicitly use stored calibration and known letters; the integrated and live notebooks do not use known letters as input. Historical T5 source patch scripts are retained as regression fixtures, not runnable notebook setup. Old evidence remains untouched. Added camera discovery and preview, DirectShow/Media Foundation selection and resolution options to the application and live validation runner; README gives the Camo Studio Windows setup.

Verification: 102 T5 tests ran, 90 passed and 12 skipped because OpenCV was absent. After relocating historical fixtures, the 20 AR-state and 12 integration tests were repeated (29 passed, 3 skipped). Python compilation, all eleven notebooks' code-cell compilation and both CLI help commands passed. Actual notebook execution, OpenCV-specific paths, camera, FPS, recognition accuracy and recovery latency were not tested in this environment. No numeric improvement is claimed; run the live acceptance scenarios before final submission. Historical results cannot establish improvement on the refactored application.
