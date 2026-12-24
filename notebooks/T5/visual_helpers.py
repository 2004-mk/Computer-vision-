"""Small helper functions for offline figures only; never used by live runtime."""
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np
from src.T3.fixtures import build_neighbor_map
from src.T3.word_search import search_exact, load_words
from src.T5.projection import _warp_numpy


def load_sample(root, label="T01", canonical=None):
    data = root/"outputs/t2/real_world_geometry"/label/"perspective_data.npz"
    with np.load(data,allow_pickle=False) as g:
        g = {k:int(g[k]) if np.ndim(g[k])==0 else g[k] for k in g.files}
    g["corners"] = g["source_points"]
    frame = next((root/"data/snapshots/live_testing").glob(f"*/{label}_*.jpg"))
    image = np.asarray(Image.open(frame).convert("RGB"))[:,:,::-1].copy()
    if canonical is not None:
        S=np.diag([(canonical["warp_width"]-1)/(g["warp_width"]-1),
                   (canonical["warp_height"]-1)/(g["warp_height"]-1),1.])
        H = S @ g["homography_matrix"]
        g = dict(canonical,corners=g["corners"],homography_matrix=H,
                 inverse_homography_matrix=np.linalg.inv(H))
    return image,g


def fixture_solution(root):
    folder=root/"data/T3/fixtures/computer_vision"
    matrix=np.array([list(r) for r in (folder/"ground_truth.txt").read_text().splitlines()])
    words=load_words(folder/"words.txt")
    rows,cols=matrix.shape
    matches=search_exact(matrix.tolist(),words,build_neighbor_map(rows,cols))
    return dict(rows=rows,cols=cols,matrix=matrix,results=[
        dict(word=w.word,found=w.found,status="exact" if w.found else "not_found",
             matches=[dict(cells=m.cells,start=m.cells[0],end=m.cells[-1]) for m in w.matches])
        for w in matches])


def warp(image,H,size,backend):
    if backend=="opencv":
        import cv2 as cv
        return cv.warpPerspective(image,H,size)
    a=np.asarray(image,np.float32)
    n=1 if a.ndim==2 else a.shape[2]
    packed=np.zeros((*a.shape[:2],4),np.float32)
    packed[...,:n]=a.reshape(*a.shape[:2],n)
    out=_warp_numpy(packed,H,*size)[...,:n]
    return np.rint(out).clip(0,255).astype(np.uint8).reshape((size[1],size[0]) if n==1 else (size[1],size[0],n))


def align(frame,g,backend,size=128):
    H=np.diag([(size-1)/(g["warp_width"]-1),(size-1)/(g["warp_height"]-1),1.]) @ g["homography_matrix"]
    gray=np.rint(frame @ np.array([.114,.587,.299])).astype(np.uint8)
    return warp(gray,H,(size,size),backend)


def panel(items, width=320):
    """Resize and label BGR or gray images without matplotlib."""
    pieces=[]
    for title,im in items:
        a=np.asarray(im)
        if a.dtype==bool: a=a.astype(np.uint8)*255
        a=np.clip(a,0,255).astype(np.uint8)
        if a.ndim==3: a=a[:,:,::-1]
        pic=Image.fromarray(a).convert("RGB")
        height=round(pic.height*width/pic.width)
        pic=pic.resize((width,height),Image.Resampling.NEAREST if pic.width<=128 else Image.Resampling.BILINEAR)
        canvas=Image.new("RGB",(width,height+28),"white")
        canvas.paste(pic,(0,28))
        ImageDraw.Draw(canvas).text((7,7),title,fill="black")
        pieces.append(canvas)
    out=Image.new("RGB",(width*len(pieces),max(p.height for p in pieces)),"#eeeeee")
    for i,p in enumerate(pieces):out.paste(p,(i*width,0))
    return out
