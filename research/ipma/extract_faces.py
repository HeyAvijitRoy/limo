"""Detect faces and compute encodings for a dataset, with LIMO's pipeline or an alternative backend.

Backends
  dlib_hog : LIMO as shipped (vision_core.load_and_downscale_image + extract_faces_and_embeddings)
  dlib_cnn : same image and encoder, dlib's CNN (MMOD) detector instead of HOG
  sface    : same image, OpenCV YuNet detector + SFace encoder (128-d, L2-normalised)

Output: results/ipma/faces/<dataset>_<backend>_<max_edge>.npz (file, box in original pixels as
top,right,bottom,left, enc) and a .json with per-image sizes, timings and run metadata.

Usage: python research/ipma/extract_faces.py --dataset gallagher --backend dlib_hog --max-edge 1024
"""

import argparse
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

import common

_backend = None
_max_edge = None
_models = None


def init(backend, max_edge):
    global _backend, _max_edge, _models
    import cv2
    cv2.setNumThreads(1)
    _backend, _max_edge = backend, max_edge
    if backend == "dlib_cnn":
        import dlib
        from limo_project.engine import faces
        _models = dlib.cnn_face_detection_model_v1(faces.model_path("mmod_human_face_detector.dat"))
    elif backend == "sface":
        _models = (
            cv2.FaceDetectorYN.create(str(common.MODELS / "face_detection_yunet_2023mar.onnx"), "", (320, 320),
                                      0.9, 0.3, 5000),
            cv2.FaceRecognizerSF.create(str(common.MODELS / "face_recognition_sface_2021dec.onnx"), ""),
        )


def analyse(path):
    import cv2
    from limo_project.engine import faces
    from limo_project.engine.vision_core import extract_faces_and_embeddings, load_and_downscale_image

    wall0, cpu0 = time.perf_counter(), time.process_time()
    image, orig_w, orig_h = load_and_downscale_image(str(path), _max_edge, strict=True)
    h, w = image.shape[:2]
    if _backend == "dlib_hog":
        locations, encodings = extract_faces_and_embeddings(image, strict=True)
        encodings = [np.asarray(e) for e in encodings]
    elif _backend == "dlib_cnn":
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        locations = []
        for d in _models(rgb, faces.DETECTOR_UPSAMPLE):
            r = d.rect
            locations.append((max(r.top(), 0), min(r.right(), w), min(r.bottom(), h), max(r.left(), 0)))
        encodings = [np.asarray(e) for e in faces.face_encodings(rgb, locations)]
    else:
        detector, recognizer = _models
        detector.setInputSize((w, h))
        _, found = detector.detect(image)
        locations, encodings = [], []
        for row in ([] if found is None else found):
            x, y, bw, bh = row[:4]
            locations.append((max(y, 0), min(x + bw, w), min(y + bh, h), max(x, 0)))
            feature = recognizer.feature(recognizer.alignCrop(image, row)).reshape(-1).astype(np.float64)
            encodings.append(feature / np.linalg.norm(feature))
    wall, cpu = time.perf_counter() - wall0, time.process_time() - cpu0
    sx, sy = orig_w / w, orig_h / h
    boxes = [(t * sy, r * sx, b * sy, l * sx) for t, r, b, l in locations]
    return str(path), (orig_w, orig_h), boxes, encodings, wall, cpu


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["gallagher", "lfw"], required=True)
    parser.add_argument("--backend", choices=["dlib_hog", "dlib_cnn", "sface"], default="dlib_hog")
    parser.add_argument("--max-edge", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    if args.dataset == "gallagher":
        paths = common.gallagher_images()
        root = common.GALLAGHER / "images"
    else:
        paths = common.lfw_images()
        root = common.LFW
    tag = f"{args.dataset}_{args.backend}_{args.max_edge}"
    common.FACES.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, initializer=init, initargs=(args.backend, args.max_edge)) as pool:
        results = pool.map(analyse, paths, chunksize=8)
    elapsed = time.perf_counter() - started

    files, boxes, encs, sizes, timing = [], [], [], {}, []
    for path, size, found_boxes, found_encs, wall, cpu in results:
        name = Path(path).relative_to(root).as_posix() if args.dataset == "lfw" else Path(path).name
        sizes[name] = size
        timing.append({"file": name, "faces": len(found_boxes), "wall_s": wall, "cpu_s": cpu})
        for box, enc in zip(found_boxes, found_encs):
            files.append(name)
            boxes.append(box)
            encs.append(enc)
    dim = len(encs[0]) if encs else 128
    np.savez_compressed(common.FACES / f"{tag}.npz", name=np.array(files), box=np.array(boxes, dtype=np.float64).reshape(-1, 4),
                        enc=np.array(encs, dtype=np.float64).reshape(-1, dim))
    meta = common.run_metadata(dataset=args.dataset, backend=args.backend, max_edge=args.max_edge,
                               workers=args.workers, images=len(paths), faces=len(files),
                               elapsed_s=elapsed, image_sizes=sizes, timing=timing)
    common.write_json(common.FACES / f"{tag}.json", meta)
    print(f"{tag}: {len(paths)} images, {len(files)} faces, {elapsed:.1f} s")


if __name__ == "__main__":
    main()
