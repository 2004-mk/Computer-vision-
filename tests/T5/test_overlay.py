import unittest
from pathlib import Path
import numpy as np
from src.T5 import AROverlayBuilder, composite_preview
from src.T3.fixtures import build_neighbor_map
from src.T3.word_search import search_exact, load_words


def geometry(n=8, width=320, height=400):
    x = np.linspace(0, width, n + 1)
    y = np.linspace(0, height, n + 1)
    return dict(grid_rows=n, grid_columns=n, warp_width=width, warp_height=height,
                row_boundaries=y, column_boundaries=x,
                row_centers=(y[:-1]+y[1:])/2, column_centers=(x[:-1]+x[1:])/2,
                homography_matrix=np.eye(3))


def result(n, *entries):
    return dict(rows=n, cols=n, results=[
        dict(word=word, found=bool(paths), status="exact" if paths else "not_found",
             matches=[dict(cells=list(path), start=path[0], end=path[-1]) for path in paths])
        for word, paths in entries])


class OverlayTests(unittest.TestCase):
    def setUp(self):
        self.b = AROverlayBuilder()
        self.g = geometry()

    def build(self, *entries):
        return self.b.build(self.g, result(self.g["grid_rows"], *entries), session_id=1)

    def test_grid_size_and_empty(self):
        for size in (8, 10, 16):
            self.g = geometry(size, 512, 512)
            overlay = self.build(("CAT", []))
            self.assertEqual(overlay.bgra.shape, (512, 512, 4))
            self.assertEqual(overlay.bgra.dtype, np.float32)
            self.assertFalse(overlay.bgra.any())
            self.assertFalse(overlay.bgra.flags.writeable)

    def test_all_eight_directions_centers(self):
        for dr, dc in ((0,1),(0,-1),(1,0),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1)):
            path = [(3+i*dr, 3+i*dc) for i in range(3)]
            overlay = self.build(("CAT", [path])).bgra
            for r,c in path:
                x,y = int(self.g["column_centers"][c]), int(self.g["row_centers"][r])
                self.assertAlmostEqual(float(overlay[y,x,3]), .35, places=5)

    def test_round_caps_and_transparency(self):
        overlay = self.build(("CAT", [[(2,2),(2,3),(2,4)]])).bgra
        x,y = 100,125
        self.assertAlmostEqual(float(overlay[y,x-8,3]), .35, places=5)
        self.assertEqual(overlay[y-11,x-11,3],0)
        self.assertEqual(overlay[0,0,3],0)
        white = np.full((400,320,3),255,np.uint8)
        out = composite_preview(white,overlay)
        self.assertTrue(np.all(out[0,0]==255))

    def test_crossing_colors_and_self_union(self):
        h=[(3,2),(3,3),(3,4)]
        v=[(2,3),(3,3),(4,3)]
        o = self.build(("CAT",[h,h]),("DOG",[v]))
        x,y=140,175
        self.assertAlmostEqual(float(o.bgra[y,x,3]), 1-(1-.35)**2, places=5)
        c0=np.asarray(o.words[0].color_bgr)/255
        c1=np.asarray(o.words[1].color_bgr)/255
        np.testing.assert_allclose(o.bgra[y,x,:3],.35*c0*(1-.35)+.35*c1,atol=1e-6)
        self.assertEqual(o.words[0].match_count,1)
        self.assertTrue(np.all(o.bgra[...,:3] <= o.bgra[...,3:4] + 1e-6))

    def test_repeated_word_and_single_letter(self):
        o=self.build(("CAT",[[(0,0),(0,1),(0,2)],[(6,2),(6,3),(6,4)]]),("A",[[(4,4)]]))
        self.assertEqual(o.words[0].match_count,2)
        for r,c in ((0,0),(6,4),(4,4)):
            self.assertGreater(o.bgra[int(self.g["row_centers"][r]),int(self.g["column_centers"][c]),3],0)

    def test_cache_ignores_pose_but_not_session_or_geometry(self):
        s=result(8,("CAT",[[(1,1),(1,2),(1,3)]]))
        first=self.b.build(self.g,s,session_id=1)
        moved=dict(self.g,homography_matrix=np.array([[1,0,20],[0,1,30],[0,0,1]]))
        self.assertIs(first,self.b.build(moved,s,session_id=1))
        self.assertEqual(self.b.build_count,1)
        self.assertEqual(self.b.cache_hits,1)
        self.assertIsNot(first,self.b.build(moved,s,session_id=2))
        resized=geometry(8,640,640)
        self.assertEqual(self.b.build(resized,s,session_id=2).bgra.shape,(640,640,4))
        self.b.clear()
        self.assertIsNot(first,self.b.build(self.g,s,session_id=1))

    def test_changed_solution_rebuilds(self):
        a=self.build(("CAT",[[(1,1),(1,2),(1,3)]]))
        b=self.build(("CAT",[[(2,1),(2,2),(2,3)]]))
        self.assertIsNot(a,b)
        self.assertEqual(b.bgra[75,60,3],0)

    def test_invalid_matches_rejected_and_cache_cleared(self):
        first=self.build(("CAT",[[(1,1),(1,2),(1,3)]]))
        for path in ([(0,0),(0,1),(0,8)],[(0,0),(1,1),(1,2)],[(0,0),(0,2),(0,4)]):
            with self.assertRaises(ValueError):
                self.build(("CAT",[path]))
        self.assertIsNot(first,self.build(("CAT",[[(1,1),(1,2),(1,3)]])))

    def test_tolerant_style(self):
        s=result(8,("CAT",[[(1,1),(1,2),(1,3)]]))
        s["results"][0]["status"]="tolerant"
        o=self.b.build(self.g,s,session_id=1)
        self.assertAlmostEqual(float(o.bgra[75,60,3]),.35*.65,places=5)

    def test_all_saved_t2_geometries_with_existing_t3_search(self):
        root=Path(__file__).resolve().parents[2]
        fixture=root/"data/T3/fixtures/computer_vision"
        matrix=np.array([list(r) for r in (fixture/"ground_truth.txt").read_text().splitlines()])
        words=load_words(fixture/"words.txt")
        rows,cols=matrix.shape
        matches=search_exact(matrix.tolist(),words,build_neighbor_map(rows,cols))
        solution=dict(rows=rows,cols=cols,matrix=matrix,results=[
            dict(word=w.word,found=w.found,status="exact" if w.found else "not_found",
                 matches=[dict(cells=m.cells,start=m.cells[0],end=m.cells[-1]) for m in w.matches])
            for w in matches])
        paths=sorted((root/"outputs/t2/real_world_geometry").glob("*/perspective_data.npz"))
        self.assertEqual(len(paths),10)
        for path in paths:
            with np.load(path,allow_pickle=False) as g:
                g={k:(int(g[k]) if np.ndim(g[k])==0 else g[k]) for k in g.files}
            o=self.b.build(g,solution,session_id=path.parent.name)
            for w in solution["results"]:
                for match in w["matches"]:
                    for r,c in match["cells"]:
                        x,y=round(float(g["column_centers"][c])),round(float(g["row_centers"][r]))
                        self.assertGreater(o.bgra[y,x,3],0)
            self.assertEqual([w.word for w in o.words if w.status=="not_found"],["ROBOT","ZEBRA"])

if __name__=="__main__":
    unittest.main()
