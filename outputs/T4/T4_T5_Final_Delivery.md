# T4 to T5 — Final delivery supplement

Use `src.T4.T4StatefulRuntime` and the existing T4_T5_Interface.json.
See the T4 README for the runtime contract and cleanup.
Use current-frame geometry for projection; clear stale overlays on loss or
session change. Do not render invalid solutions. T5 owns overlay smoothing,
mirror handling, status display and final application recording.

Review partial physical validation and dependency findings before integration.
No T5 implementation is included here.
