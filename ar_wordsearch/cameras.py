def camera_backend(name):
    import cv2

    return {"auto": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}[name]


def list_cameras(backend, count=8, size=(1280, 720)):
    import cv2
    from src.T1.video_source import VideoSource

    devices = []
    for index in range(count):
        try:
            with VideoSource(index, camera_backend=camera_backend(backend), camera_size=size) as source:
                ok, frame = source.read()
                if ok and frame is not None:
                    devices.append((index, source.backend_name, frame.shape[1], frame.shape[0]))
        except (ValueError, RuntimeError, OSError, cv2.error):
            continue
    return devices


def preview_camera(index, backend, size):
    import cv2
    from src.T1.video_source import VideoSource

    with VideoSource(index, camera_backend=camera_backend(backend), camera_size=size) as source:
        print(f"Camera {index}, backend {source.backend_name}. Q or Escape to exit.")
        try:
            while True:
                ok, frame = source.read()
                if not ok or frame is None:
                    raise RuntimeError("Camera did not deliver a frame")
                cv2.imshow(f"Camera {index}", frame)
                if cv2.waitKey(1) & 255 in (ord("q"), 27):
                    break
        finally:
            cv2.destroyAllWindows()
