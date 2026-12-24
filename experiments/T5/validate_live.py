"""T5.8 live trials, evidence snapshots, and blind independent annotation."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np

from src.T3.word_search import load_words
from src.T5.validation import (SCENARIOS,corner_error,occlusion_leakage,
                               minimum_cell_side,summarize_trial,collect_corner_results)


def write_json(path, value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding="utf-8")


def active(result):
    return result.render_corners is not None and any(w.match_count>0 for w in result.words)


def save_snapshot(folder, frame, result, pipeline, index):
    import cv2 as cv
    from src.T5.overlay import AROverlayBuilder
    from src.T5.integration import palette_for

    dest=folder/"snapshots"/f"frame_{index:06d}"
    dest.mkdir(parents=True,exist_ok=True)
    out=result.output
    geometry=out.geometry
    meta=dict(frame=index,session=out.session_id,state=out.state,status=result.status,
              ar_active=bool(active(result)),mask_ratio=result.occlusion,
              grid_rows=None,grid_columns=None,raw_corners=None,render_corners=None,
              words=[dict(word=w.word,status=w.status,matches=w.match_count) for w in result.words])
    if geometry is not None and out.geometry_valid:
        meta.update(grid_rows=int(geometry["grid_rows"]),grid_columns=int(geometry["grid_columns"]),
                    raw_corners=np.asarray(geometry["corners"]).tolist())
    if result.render_corners is not None:
        meta["render_corners"]=np.asarray(result.render_corners).tolist()
    images={"raw.png":frame,"masked_ar.png":result.image}
    if active(result) and pipeline.gate.solution is not None:
        # Diagnostic counterfactual only. Reconstruct the SAME rendered pose,
        # without the occlusion mask and without touching the live overlay cache.
        corners=np.asarray(result.render_corners,np.float32)
        target=np.asarray(geometry["destination_points"],np.float32)
        H=cv.getPerspectiveTransform(corners,target)
        pose=dict(geometry,homography_matrix=H,inverse_homography_matrix=np.linalg.inv(H))
        builder=AROverlayBuilder(palette=palette_for(len(pipeline.words)))
        overlay=builder.build(geometry,pipeline.gate.solution,session_id=out.session_id)
        images["unmasked_counterfactual.png"]=pipeline.projector.render(frame,overlay,pose)
    for name,image in images.items():
        if not cv.imwrite(str(dest/name),image):
            raise RuntimeError(f"Could not save {dest/name}")
    write_json(dest/"capture.json",meta)
    print("Saved:",dest)


def capture(args):
    import cv2 as cv
    from src.video_source import VideoSource
    from src.T5.integration import ARPipeline
    from src.T5.status_bar import draw_status

    words=load_words(args.words)
    if not 5<=len(words)<=10:
        raise ValueError("The official live trial expects 5–10 requested words.")
    stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder=Path(args.output)/f"{stamp}_{args.scenario}"
    folder.mkdir(parents=True)
    source=VideoSource(args.source,camera_backend=cv.CAP_ANY,camera_size=(1280,720))
    pipe=None
    started=None
    previous=None
    measured_fps=[]
    index=0
    meta=dict(scenario=args.scenario,source="live_camera",camera_index=args.source,
              requested_resolution=[1280,720],requested_seconds=args.seconds,
              words=list(words),normalize_lighting=args.normalize_lighting,
              started_with_ar=False,overlay_builds_before=0,word_searches_before=0)
    write_json(folder/"trial.json",meta)
    fields=["frame","elapsed_s","width","height","session","state","ar_status",
            "fps","capture_ms","pipeline_ms","t4_ms","full_detection","tracking_good",
            "ar_active","recognition_submitted","recognition_accepted","word_searches",
            "overlay_builds","redetection","identity","mask_ratio","lk_reprojection_px",
            "smoothing_corner_delta_px","mirror"]
    print(SCENARIOS[args.scenario])
    print("Wait for clean solved grid. B=start timed trial | S=save evidence | R=reset | M=mirror | D=debug | Q=exit")
    print("Output:",folder)
    mirror,debug=args.mirror,args.debug
    try:
        pipe=ARPipeline(words,normalize_lighting=args.normalize_lighting)
        cv.namedWindow("T5.8 Live Validation",cv.WINDOW_NORMAL)
        with (folder/"frames.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            while True:
                begin=perf_counter()
                ok,frame=source.read()
                capture_ms=(perf_counter()-begin)*1000
                if not ok or frame is None:break
                index+=1
                result=pipe.update(frame)
                fps=median(measured_fps[-30:]) if measured_fps else 0.
                shown=draw_status(result,words,fps,mirror=mirror,debug=debug)
                timer="B: START trial" if started is None else f"{args.scenario}: {perf_counter()-started:.1f}/{args.seconds}s"
                cv.putText(shown,timer,(10,24),cv.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),2,cv.LINE_AA)
                cv.imshow("T5.8 Live Validation",shown)
                key=cv.waitKey(1)&255
                end=perf_counter()
                if started is not None:
                    measured=1/max(end-previous,1e-6)
                    measured_fps.append(measured)
                    previous=end
                    o=result.output
                    t=pipe.runtime.tracker.last_result or {}
                    writer.writerow(dict(frame=index,elapsed_s=round(end-started,4),
                        width=frame.shape[1],height=frame.shape[0],session=o.session_id,
                        state=o.state,ar_status=result.status,fps=round(measured,3),
                        capture_ms=round(capture_ms,3),pipeline_ms=round(result.processing_ms,3),
                        t4_ms=round(o.processing_ms,3),full_detection=int(o.full_detection),
                        tracking_good=int(o.tracking_good),ar_active=int(active(result)),
                        recognition_submitted=int(o.recognition_submitted),
                        recognition_accepted=int(o.recognition_accepted),
                        word_searches=pipe.runtime.search.executed_searches,
                        overlay_builds=result.overlay_builds,redetection=int(result.redetected),
                        identity=result.identity,mask_ratio=result.occlusion,
                        lk_reprojection_px=t.get("reprojection_error"),
                        smoothing_corner_delta_px=result.pose_delta_px,mirror=int(mirror)))
                if key in (ord("q"),27):break
                if key==ord("b") and started is None:
                    if not active(result):
                        print("Wait for a solved visible grid before starting.")
                    else:
                        meta.update(started_with_ar=True,overlay_builds_before=result.overlay_builds,
                                    word_searches_before=pipe.runtime.search.executed_searches)
                        write_json(folder/"trial.json",meta)
                        started=previous=end
                        print("Measurement started.")
                if key==ord("s"):
                    save_snapshot(folder,frame,result,pipe,index)
                if key==ord("r"):pipe.reset()
                if key==ord("m"):mirror=not mirror
                if key==ord("d"):debug=not debug
                if started is not None and end-started>=args.seconds:break
    finally:
        source.release()
        if pipe is not None:pipe.close()
        cv.destroyAllWindows()
    summary=summarize_trial(folder)
    write_json(folder/"summary.json",summary)
    print(json.dumps(summary,indent=2))
    print("Folder:",folder)


def pick_points(image,title,count=None):
    """Mark on the raw image only; never show predicted locations."""
    import cv2 as cv
    height,width=image.shape[:2]
    scale=min(1.,1100/width,700/height)
    small=cv.resize(image,(max(1,round(width*scale)),max(1,round(height*scale))))
    sh,sw=small.shape[:2]
    points=[]
    cv.namedWindow(title,cv.WINDOW_AUTOSIZE)
    def click(event,x,y,flags,param):
        if event==cv.EVENT_LBUTTONDOWN and (count is None or len(points)<count):
            points.append((x,y))
    cv.setMouseCallback(title,click)
    try:
        while True:
            view=small.copy()
            for i,(x,y) in enumerate(points):
                cv.circle(view,(x,y),4,(0,255,255),-1)
                cv.putText(view,str(i+1),(x+6,y-5),cv.FONT_HERSHEY_SIMPLEX,.45,(0,255,255),1)
            cv.imshow(title,view)
            key=cv.waitKey(25)&255
            if key==ord("u") and points:points.pop()
            if key in (ord("s"),27,ord("q")):return None
            if key in (10,13) and (len(points)==count if count is not None else len(points)>=3):
                return np.asarray(points,float)*[width/sw,height/sh]
    finally:
        cv.destroyWindow(title)


def annotate(folder, scenario=None):
    import cv2 as cv
    folder=Path(folder)
    trials=sorted(folder.glob("snapshots/*/capture.json"))
    if not trials:
        print("No saved snapshots. Press S during a live trial.");return
    scenario=scenario or json.loads((folder/"trial.json").read_text())["scenario"]
    for path in trials:
        dest=path.parent
        target=dest/"annotation.json"
        if target.exists():
            print("Already annotated:",dest.name);continue
        capture_meta=json.loads(path.read_text())
        if capture_meta["render_corners"] is None:
            print("No rendered pose:",dest.name);continue
        image=cv.imread(str(dest/"raw.png"))
        if image is None:
            print("Missing raw image:",dest);continue
        print(dest.name,": click 4 corners of BLACK GRID FRAME (cyclic order). Enter=save, U=undo, S=skip.")
        points=pick_points(image,"Mark real grid corners (raw)",4)
        if points is None:continue
        try:
            render=corner_error(capture_meta["render_corners"],points)
            raw=corner_error(capture_meta["raw_corners"],points)
            data=dict(annotated_corners=points.tolist(),render_error=render,raw_error=raw,
                      minimum_cell_side_px=minimum_cell_side(points,capture_meta["grid_rows"],capture_meta["grid_columns"]))
        except ValueError as error:
            print("Invalid annotation:",error);continue
        if scenario in ("hand","pen") and (dest/"unmasked_counterfactual.png").is_file():
            print("Mark a polygon around the real occluder. Enter=save, U=undo, S=skip.")
            polygon=pick_points(image,"Mark real occluder (raw)")
            if polygon is not None:
                mask=np.zeros(image.shape[:2],np.uint8)
                cv.fillPoly(mask,[np.rint(polygon).astype(np.int32)],255)
                masked=cv.imread(str(dest/"masked_ar.png"))
                unmasked=cv.imread(str(dest/"unmasked_counterfactual.png"))
                data["occlusion"]=occlusion_leakage(image,masked,unmasked,mask>0)
                data["occluder_polygon"]=polygon.tolist()
                cv.imwrite(str(dest/"annotated_occluder.png"),mask)
        write_json(target,data)
        # Predictions displayed only AFTER annotation is written.
        comparison=image.copy()
        for p,q in zip(np.asarray(capture_meta["render_corners"]),render["matched_annotation"]):
            a=tuple(np.rint(q).astype(int));b=tuple(np.rint(p).astype(int))
            cv.circle(comparison,a,4,(0,255,0),-1)
            cv.circle(comparison,b,4,(0,0,255),-1)
            cv.line(comparison,a,b,(255,255,0),1)
        cv.imwrite(str(dest/"corner_comparison.png"),comparison)
        print("Render corner mean / RMSE / max (px):",*[round(render[k],3) for k in ("mean_px","rmse_px","max_px")])
    data=collect_corner_results(folder)
    write_json(folder/"annotations_summary.json",data)
    print("Annotations saved:",len(data))


def main():
    p=argparse.ArgumentParser(description="T5.8 live acceptance (independent evidence)")
    p.add_argument("--source",type=int,default=0)
    p.add_argument("--words",default="data/T3/fixtures/computer_vision/words.txt")
    p.add_argument("--scenario",choices=SCENARIOS,default="stationary")
    p.add_argument("--seconds",type=float,default=20)
    p.add_argument("--output",default="outputs/t5/validation")
    p.add_argument("--mirror",action="store_true")
    p.add_argument("--debug",action="store_true")
    p.add_argument("--normalize-lighting",action="store_true")
    p.add_argument("--annotate",type=Path,help="Annotate saved live trial, no camera")
    p.add_argument("--summarize",type=Path,help="Summarize measured trial, no camera")
    args=p.parse_args()
    if args.annotate:
        annotate(args.annotate)
    elif args.summarize:
        print(json.dumps(summarize_trial(args.summarize),indent=2))
    elif args.seconds<5:
        p.error("Use a measured trial of at least five seconds.")
    else:
        capture(args)


if __name__=="__main__":
    main()
