import importlib.util
import unittest
import numpy as np
from src.T5.pose_smoothing import PoseSmoother
from src.T5.projection import project_points


BASE=np.array([[200,150],[600,160],[620,540],[180,530]],dtype=float)
DST=np.array([[0,0],[399,0],[399,399],[0,399]],dtype=float)

def geom(corners):
    return dict(corners=np.array(corners,dtype=float),destination_points=DST.copy(),
                warp_width=400,warp_height=400)


class SmoothingTests(unittest.TestCase):
    def setUp(self):
        self.s=PoseSmoother(backend="numpy")

    def get(self,corners,t,session=1):
        return self.s.update(geom(corners),t,session_id=session)

    def test_initial_and_homography(self):
        out=self.get(BASE,0)
        np.testing.assert_array_equal(out["corners"],BASE)
        np.testing.assert_allclose(project_points(out["homography_matrix"],BASE),DST,atol=1e-6)
        np.testing.assert_allclose(project_points(out["inverse_homography_matrix"],DST),BASE,atol=1e-6)

    def test_raw_geometry_not_mutated(self):
        g=geom(BASE+1)
        g["homography_matrix"]=np.eye(3)
        g["inverse_homography_matrix"]=np.eye(3)
        self.get(BASE,0)
        self.s.update(g,1/30,session_id=1)
        np.testing.assert_array_equal(g["corners"],BASE+1)
        np.testing.assert_array_equal(g["homography_matrix"],np.eye(3))

    def test_static_jitter_reduction(self):
        rng=np.random.default_rng(42)
        raw=BASE+rng.normal(0,1.5,(180,4,2))
        smooth=np.array([self.get(p,i/30)["corners"] for i,p in enumerate(raw)])
        r=np.sqrt(np.mean((raw[20:]-BASE)**2))
        f=np.sqrt(np.mean((smooth[20:]-BASE)**2))
        self.assertLess(f,r*.75)

    def test_fast_motion_beats_fixed_lowpass(self):
        raw=np.array([BASE+[3*i,0] for i in range(90)])
        smooth=np.array([self.get(p,i/30)["corners"] for i,p in enumerate(raw)])
        fixed=PoseSmoother(beta=0,backend="numpy")
        slow=np.array([fixed.update(geom(p),i/30,session_id=1)["corners"] for i,p in enumerate(raw)])
        self.assertLess(np.mean(abs(smooth[15:]-raw[15:])),np.mean(abs(slow[15:]-raw[15:])))

    def test_session_change_and_reset(self):
        self.get(BASE,0)
        np.testing.assert_array_equal(self.get(BASE+100,.03,2)["corners"],BASE+100)
        self.s.reset()
        np.testing.assert_array_equal(self.get(BASE-50,.06,2)["corners"],BASE-50)

    def test_long_gap_resets(self):
        self.get(BASE,0)
        np.testing.assert_array_equal(self.get(BASE+100,1)["corners"],BASE+100)

    def test_irregular_timestamps(self):
        for t,offset in [(0,0),(.025,3),(.08,7),(.11,9)]:
            out=self.get(BASE+offset,t)
            np.testing.assert_allclose(project_points(out["inverse_homography_matrix"],DST),out["corners"],atol=1e-6)

    def test_invalid_quadrilateral_rejected_and_reset(self):
        self.get(BASE,0)
        with self.assertRaises(ValueError):
            self.get(BASE[[0,2,1,3]],.03)
        np.testing.assert_array_equal(self.get(BASE+30,.06)["corners"],BASE+30)

    def test_geometry_change_resets(self):
        self.get(BASE,0)
        g=geom(BASE+50)
        g["warp_width"]=800
        g["destination_points"]=DST*np.array([2.,1.])
        out=self.s.update(g,.03,session_id=1)
        np.testing.assert_array_equal(out["corners"],BASE+50)

    @unittest.skipUnless(importlib.util.find_spec("cv2"),"OpenCV not installed")
    def test_opencv_matches_numpy(self):
        cv=PoseSmoother(backend="opencv")
        for i in range(12):
            p=BASE+np.array([2*i,.5*i])
            a=self.get(p,i/30)
            b=cv.update(geom(p),i/30,session_id=1)
            np.testing.assert_allclose(a["corners"],b["corners"],atol=1e-8)
            points=np.array([[10,10],[200,200],[390,390]],float)
            np.testing.assert_allclose(project_points(a["inverse_homography_matrix"],points),
                                       project_points(b["inverse_homography_matrix"],points),atol=.01)

if __name__=="__main__":
    unittest.main()
