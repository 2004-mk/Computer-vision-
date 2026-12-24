import csv
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from src.T5.validation import corner_error,occlusion_leakage,minimum_cell_side,summarize_trial


class IndependentMetricsTests(unittest.TestCase):
    def setUp(self):
        self.gt=np.array([[10,10],[110,10],[110,110],[10,110]],float)

    def test_corner_known_offset(self):
        result=corner_error(self.gt+[3,4],self.gt)
        self.assertAlmostEqual(result["mean_px"],5)
        self.assertAlmostEqual(result["rmse_px"],5)
        self.assertAlmostEqual(result["max_px"],5)

    def test_cyclic_and_reverse_corner_order(self):
        self.assertEqual(corner_error(self.gt,np.roll(self.gt[::-1],2,axis=0))["rmse_px"],0)

    def test_reject_crossed_corners(self):
        with self.assertRaises(ValueError):
            corner_error(self.gt,self.gt[[0,2,1,3]])

    def test_approximate_cell_size(self):
        self.assertAlmostEqual(minimum_cell_side(self.gt,10,10),10.,places=5)

    def test_occlusion_leakage_known_pixels(self):
        raw=np.full((10,10,3),200,np.uint8)
        mask=np.zeros((10,10),bool);mask[2:6,3:7]=True
        unmasked=raw.copy();unmasked[4:6,:]=170
        masked=unmasked.copy();masked[mask]=raw[mask]
        masked[4,3]=170 # one of eight crossing pixels leaks
        result=occlusion_leakage(raw,masked,unmasked,mask)
        self.assertEqual(result["overlay_crossing_pixels"],8)
        self.assertEqual(result["leaked_pixels"],1)
        self.assertAlmostEqual(result["protected_ratio"],.875)
        self.assertIsNone(occlusion_leakage(raw,masked,raw,mask)["protected_ratio"])


class TrialSummaryTests(unittest.TestCase):
    def create(self,folder,scenario="stationary",width=1280,height=720,fps=20,full_rate=.1,active=1,n=120):
        meta=dict(scenario=scenario,started_with_ar=True,overlay_builds_before=1,word_searches_before=1)
        (folder/"trial.json").write_text(json.dumps(meta))
        fields=["elapsed_s","width","height","fps","ar_active","full_detection","tracking_good",
                "pipeline_ms","t4_ms","overlay_builds","word_searches","recognition_submitted","redetection"]
        with (folder/"frames.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            for i in range(n):
                writer.writerow(dict(elapsed_s=(i+1)/fps,width=width,height=height,fps=fps,
                    ar_active=active,full_detection=int(i<n*full_rate),tracking_good=1,
                    pipeline_ms=35,t4_ms=20,overlay_builds=1,word_searches=1,recognition_submitted=0,redetection=0))

    def test_pass_at_required_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);self.create(p);s=summarize_trial(p)
            self.assertEqual(s["fps_status"],"PASS")
            self.assertEqual(s["detection_status"],"PASS")
            self.assertAlmostEqual(s["full_detection_ratio"],.1)
            self.assertEqual(s["new_overlay_builds"],0)

    def test_wrong_resolution_and_unstable_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);self.create(p,width=640,height=480,active=0)
            s=summarize_trial(p)
            self.assertEqual(s["fps_status"],"WRONG_RESOLUTION")
            self.assertEqual(s["detection_status"],"BASELINE_NOT_STABLE")

    def test_fail_official_thresholds(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);self.create(p,fps=12,full_rate=.25)
            s=summarize_trial(p)
            self.assertEqual(s["fps_status"],"FAIL")
            self.assertEqual(s["detection_status"],"FAIL")

    def test_unmeasured_and_nonstationary(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);self.create(p,n=0)
            self.assertEqual(summarize_trial(p)["fps_status"],"NOT_MEASURED")
            self.create(p,scenario="rotation")
            self.assertEqual(summarize_trial(p)["detection_status"],"NOT_APPLICABLE")
