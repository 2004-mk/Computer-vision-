import importlib.util
import unittest
import numpy as np
from src.T5.projection import ARProjector, project_points


def sample():
    a=np.zeros((20,30,4),np.float32)
    a[6:14,8:22]=[.1,.2,.3,.5]
    return a


def geometry(M, canvas):
    return dict(inverse_homography_matrix=M, homography_matrix=np.linalg.inv(M),
                warp_width=canvas.shape[1],warp_height=canvas.shape[0])


def full(projected, size):
    a=np.zeros((*size,4),np.float32)
    x0,y0,x1,y1=projected.roi
    a[y0:y1,x0:x1]=projected.bgra
    return a


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.p=ARProjector(backend="numpy")
        self.a=sample()
        self.frame=np.full((90,120,3),200,np.uint8)

    def test_identity(self):
        actual=self.p.project(self.a,geometry(np.eye(3),self.a),self.a.shape)
        np.testing.assert_array_equal(full(actual,self.a.shape[:2]),self.a)

    def test_translation_exact(self):
        M=np.array([[1,0,20],[0,1,30],[0,0,1.]])
        actual=full(self.p.project(self.a,geometry(M,self.a),self.frame.shape),self.frame.shape[:2])
        expected=np.zeros_like(actual)
        expected[30:50,20:50]=self.a
        np.testing.assert_allclose(actual,expected,atol=1e-6)

    def test_scale_and_rotation_known_points(self):
        M=np.array([[0,-2,70],[2,0,10],[0,0,1.]])
        pts=project_points(M,[[0,0],[10,10],[20,5]])
        np.testing.assert_allclose(pts,[[70,10],[50,30],[60,50]],atol=1e-10)
        actual=full(self.p.project(self.a,geometry(M,self.a),self.frame.shape),self.frame.shape[:2])
        np.testing.assert_allclose(actual[30,50],self.a[10,10],atol=1e-6)

    def test_perspective_known_points(self):
        M=np.array([[2,0,20],[0,2,10],[.01,0,1.]])
        pts=project_points(M,[[0,0],[20,10]])
        np.testing.assert_allclose(pts,[[20,10],[50,25]],atol=1e-10)
        projected=full(self.p.project(self.a,geometry(M,self.a),self.frame.shape),self.frame.shape[:2])
        np.testing.assert_allclose(projected[25,50],self.a[10,20],atol=1e-6)

    def test_roi_equals_full_with_clipping(self):
        M=np.array([[2,.2,-12],[.15,1.8,20],[.001,.002,1.]])
        g=geometry(M,self.a)
        fast=self.p.render(self.frame,self.a,g)
        slow=ARProjector(backend="numpy",use_roi=False).render(self.frame,self.a,g)
        np.testing.assert_array_equal(fast,slow)

    def test_outside_frame_and_input_unchanged(self):
        M=np.array([[1,0,120],[0,1,100],[0,0,1.]])
        copy=self.frame.copy()
        out=self.p.render(self.frame,self.a,geometry(M,self.a))
        np.testing.assert_array_equal(out,copy)
        np.testing.assert_array_equal(self.frame,copy)
        self.assertIsNot(out,self.frame)

    def test_premultiplied_alpha_and_unchanged_outside(self):
        original=self.frame.copy()
        out=self.p.render(self.frame,self.a,geometry(np.eye(3),self.a))
        np.testing.assert_allclose(out[10,10],np.array([.1,.2,.3])*255+100,atol=0.51)
        np.testing.assert_array_equal(out[50,50],self.frame[50,50])
        np.testing.assert_array_equal(original,self.frame)

    def test_pose_changes_without_caching(self):
        g1=geometry(np.eye(3),self.a)
        g2=geometry(np.array([[1.,0,40],[0,1,30],[0,0,1]]),self.a)
        canvas=self.a.copy()
        a=self.p.render(self.frame,self.a,g1)
        b=self.p.render(self.frame,self.a,g2)
        self.assertFalse(np.array_equal(a,b))
        np.testing.assert_array_equal(canvas,self.a)

    def test_rejects_bad_geometry(self):
        for M in (np.zeros((3,3)),np.full((3,3),np.nan),
                  np.array([[1,0,0],[0,1,0],[-.1,0,1]])):
            with self.assertRaises((ValueError,np.linalg.LinAlgError)):
                self.p.project(self.a,dict(inverse_homography_matrix=M,warp_width=30,warp_height=20),self.frame.shape)
        g=geometry(np.eye(3),self.a)
        g["homography_matrix"]=np.array([[1,0,5],[0,1,0],[0,0,1.]])
        with self.assertRaises(ValueError):
            self.p.project(self.a,g,self.frame.shape)
        g=geometry(np.eye(3),self.a)
        g["warp_width"]=31
        with self.assertRaises(ValueError):
            self.p.project(self.a,g,self.frame.shape)

    def test_straight_alpha_rejected(self):
        a=self.a.copy()
        a[0,0]=[1,0,0,0]
        with self.assertRaises(ValueError):
            self.p.project(a,geometry(np.eye(3),a),self.frame.shape)

    @unittest.skipUnless(importlib.util.find_spec("cv2"),"OpenCV not installed")
    def test_opencv_matches_reference(self):
        M=np.array([[1.7,.3,12],[.2,1.6,15],[.003,.002,1.]])
        g=geometry(M,self.a)
        p=ARProjector(backend="opencv")
        actual=full(p.project(self.a,g,self.frame.shape),self.frame.shape[:2])
        expected=full(self.p.project(self.a,g,self.frame.shape),self.frame.shape[:2])
        # OpenCV INTER_LINEAR uses quantized interpolation fractions.
        np.testing.assert_allclose(actual,expected,atol=.025)
        via_roi=p.render(self.frame,self.a,g)
        via_full=ARProjector(backend="opencv",use_roi=False).render(self.frame,self.a,g)
        np.testing.assert_allclose(via_roi.astype(float),via_full.astype(float),atol=2)

if __name__=="__main__":
    unittest.main()
