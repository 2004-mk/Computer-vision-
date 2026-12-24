import importlib.util
import unittest
import numpy as np
from src.T5.occlusion import OcclusionDetector
from src.T5.projection import ARProjector
from src.T5.ar_state import ARSessionGate
from test_ar_state import geometry, output, moving


def sample():
    # A paper-like grid with high-contrast shapes; synthetic only for tests.
    image = np.full((128,128,3),235,np.uint8)
    for y in range(8,128,16):
        for x in range(8,128,16):
            image[y-4:y+4,x-2:x+2] = 30
            image[y-3:y-1,x-4:x+4] = 30
    return image


class OcclusionTests(unittest.TestCase):
    def setUp(self):
        self.frame = sample()
        self.g = geometry()
        self.d = OcclusionDetector(size=128,backend="numpy")
        self.d.capture(self.frame,self.g,session_id=1)

    def test_clean_and_global_light(self):
        for im in (self.frame, np.clip(self.frame.astype(float)-20,0,255).astype(np.uint8)):
            self.assertLess(self.d.detect(im,self.g,session_id=1).ratio,.01)

    def test_hand_and_pen(self):
        for color,region in (([100,150,205],(slice(30,75),slice(30,75))),
                             ([40,30,85],(slice(20,105),slice(60,64)))):
            image = self.frame.copy()
            image[region] = color
            r = self.d.detect(image,self.g,session_id=1)
            truth = np.zeros(r.mask.shape,bool); truth[region] = True
            self.assertGreater(r.mask[truth].mean(),.95)
            self.assertLess(r.mask[~truth].mean(),.08)

    def test_motion_changes_pose_not_difference(self):
        shifted = np.zeros((128,148,3),np.uint8)
        shifted[:,10:138] = self.frame
        self.assertLess(self.d.detect(shifted,geometry(10),session_id=1).ratio,.01)

    def test_moving_occluder_projects_to_current_pose(self):
        image = np.zeros((128,148,3),np.uint8)
        image[:,10:138] = self.frame
        image[30:75,40:85] = [100,150,205]
        g = geometry(10)
        r = self.d.detect(image,g,session_id=1)
        canvas = np.zeros((128,128,4),np.float32)
        canvas[48:52,:,:] = [.15,.1,.2,.4]
        p = ARProjector(backend="numpy")
        projected = p.project(canvas,g,image.shape)
        rendered = p.composite(image,self.d.mask_projection(r,projected,g))
        np.testing.assert_array_equal(rendered[35:70,45:80],image[35:70,45:80])
        self.assertFalse(np.array_equal(rendered[49,20],image[49,20]))

    def test_mask_alpha_and_cache_unchanged(self):
        image = self.frame.copy()
        image[30:75,30:75] = [100,150,205]
        r = self.d.detect(image,self.g,session_id=1)
        canvas = np.zeros((128,128,4),np.float32)
        canvas[48:52,:,:] = [.15,.1,.2,.4]
        p = ARProjector(backend="numpy")
        projected = p.project(canvas,self.g,image.shape)
        masked = self.d.mask_projection(r,projected,self.g)
        rendered = p.composite(image,masked)
        np.testing.assert_array_equal(rendered[35:70,35:70],image[35:70,35:70])
        self.assertFalse(np.array_equal(rendered[49,10],image[49,10]))
        self.assertGreater(projected.bgra[...,3].sum(),masked.bgra[...,3].sum())
        self.assertGreater(canvas[...,3].sum(),0)

    def test_t4_mask_and_reset(self):
        image = self.frame.copy(); image[20:40,20:40] = 0
        r = self.d.detect(image,self.g,session_id=1)
        m = self.d.rectified_mask(r,self.g)
        self.assertEqual(m.shape,(128,128))
        self.assertEqual(m.dtype,np.uint8)
        self.assertEqual(m[30,30],255)
        self.d.reset()
        with self.assertRaises(ValueError): self.d.detect(image,self.g,session_id=1)

    def test_session_mismatch(self):
        with self.assertRaises(ValueError):
            self.d.detect(self.frame,self.g,session_id=2)

    def test_masked_identity(self):
        rng=np.random.default_rng(42)
        image=rng.integers(30,230,(128,128),dtype=np.uint8)
        gate=ARSessionGate(align=lambda frame,g:frame)
        self.assertIsNotNone(gate.update(image,output(),1).solution)
        mask=np.zeros(image.shape,bool);mask[:,32:64]=True
        current=image.copy();current[mask]=100
        self.assertIsNotNone(gate.update(current,moving(),1.03,occlusion_mask=mask).solution)
        mask[:,:64]=True
        self.assertIsNone(gate.update(current,moving(3),1.06,occlusion_mask=mask).solution)

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV unavailable")
    def test_opencv_matches_reference(self):
        d=OcclusionDetector(size=128)
        d.capture(self.frame,self.g,session_id=1)
        image=self.frame.copy();image[30:75,30:75]=[100,150,205]
        a=d.detect(image,self.g,session_id=1).mask
        b=self.d.detect(image,self.g,session_id=1).mask
        self.assertGreater(np.mean(a==b),.995)
