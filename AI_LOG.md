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
