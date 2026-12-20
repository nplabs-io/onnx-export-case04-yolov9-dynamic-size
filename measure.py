"""Shared measurement: export the SAME YOLOv9t with different ways of declaring
the dynamic input size, then compare PyTorch vs ONNX Runtime on the SAME input
tensor at several input sizes."""
import io
import json
import platform
import re
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import torch  # always import torch before onnxruntime
import onnx
import onnxruntime as ort
from PIL import Image

from model import get_model
from yolo_post import bus_image_path, count_matches, detections, letterbox

OPSET = 18
# (height, width). The last one is NOT a multiple of 32 on purpose.
SIZES = [(640, 640), (480, 640), (640, 480), (320, 320), (1280, 1280), (500, 500)]
EXPORT_SIZE = (640, 640)
OUT_DIR = Path("results")

# What each path declares about the input height (H) and width (W).
DECLARED = {
    "dynamo_auto": "dynamic_shapes Dim.AUTO (torch 2.11 default style)",
    "dynamo_dynamic": "dynamic_shapes Dim.DYNAMIC",
    "dynamo_named_dim": 'dynamic_shapes Dim("height"), Dim("width")',
    "dynamo_dynamic_axes": "dynamic_axes (old-style argument, dynamo=True)",
    "dynamo_multiple_of_32": 'dynamic_shapes 32 * Dim("h"), 32 * Dim("w")  <- the fix',
    "legacy": "dynamo=False + dynamic_axes (old TorchScript exporter, what ultralytics uses)",
}


def _export(model, x, path: str, how: str):
    from torch.export import Dim

    common = dict(opset_version=OPSET, input_names=["images"], output_names=["output0"])
    axes = {"images": {2: "height", 3: "width"}, "output0": {2: "anchors"}}
    dyn = dict(dynamo=True, external_data=False)
    if how == "legacy":
        torch.onnx.export(model, (x,), path, dynamo=False, dynamic_axes=axes, **common)
    elif how == "dynamo_auto":
        torch.onnx.export(model, (x,), path, dynamic_shapes={"x": {2: Dim.AUTO, 3: Dim.AUTO}}, **dyn, **common)
    elif how == "dynamo_dynamic":
        torch.onnx.export(model, (x,), path, dynamic_shapes={"x": {2: Dim.DYNAMIC, 3: Dim.DYNAMIC}}, **dyn, **common)
    elif how == "dynamo_named_dim":
        torch.onnx.export(model, (x,), path, dynamic_shapes={"x": {2: Dim("height"), 3: Dim("width")}}, **dyn, **common)
    elif how == "dynamo_dynamic_axes":
        torch.onnx.export(model, (x,), path, dynamic_axes=axes, **dyn, **common)
    elif how == "dynamo_multiple_of_32":
        # THE FIX: tell the exporter that H and W are always multiples of 32
        # (32..2048). That is true for every YOLO input anyway.
        h = 32 * Dim("h", min=1, max=64)
        w = 32 * Dim("w", min=1, max=64)
        torch.onnx.export(model, (x,), path, dynamic_shapes={"x": {2: h, 3: w}}, **dyn, **common)
    else:
        raise ValueError(how)


def _root_error(e: BaseException) -> str:
    """Deepest cause of an exception, one readable line (no color codes)."""
    while e.__cause__ is not None:
        e = e.__cause__
    text = re.sub(r"\x1b\[[0-9;]*m", "", str(e)).strip()
    return f"{type(e).__name__}: {' '.join(text.split())[:400]}"


def _input_dims(path: str):
    m = onnx.load(path)
    d = m.graph.input[0].type.tensor_type.shape.dim
    return [x.dim_param or x.dim_value for x in d]


def run(paths: list, out_name: str):
    OUT_DIR.mkdir(exist_ok=True)
    onnx_dir = Path("onnx")
    onnx_dir.mkdir(exist_ok=True)
    img = Image.open(bus_image_path())
    model = get_model()

    inputs, letterboxes = {}, {}
    for h, w in SIZES:
        inputs[(h, w)], letterboxes[(h, w)] = letterbox(img, h, w)

    # 1) PyTorch reference at every size (PyTorch itself may refuse some sizes)
    ref, ref_err = {}, {}
    with torch.no_grad():
        for hw, arr in inputs.items():
            try:
                ref[hw] = model(torch.from_numpy(arr)).numpy()
            except Exception as e:
                ref_err[hw] = f"{type(e).__name__}: {' '.join(str(e).split())[:200]}"

    report = {
        "env": {"python": platform.python_version(), "os": platform.system(),
                "torch": torch.__version__, "onnxruntime": ort.__version__,
                "onnx": onnx.__version__, "opset": OPSET},
        "model": "yolov9t.pt (official ultralytics weights, unmodified)",
        "image": "ultralytics/assets/bus.jpg (810x1080)",
        "match_rule": "same class and IoU >= 0.5; conf 0.25; class-wise NMS IoU 0.45",
        "sizes": [f"{h}x{w}" for h, w in SIZES],
        "letterbox": {f"{h}x{w}": list(lb) for (h, w), lb in letterboxes.items()},
        "pytorch": {f"{h}x{w}": detections(ref[(h, w)]) for h, w in SIZES if (h, w) in ref},
        "pytorch_errors": {f"{h}x{w}": err for (h, w), err in ref_err.items()},
        "paths": {},
    }

    x0 = torch.from_numpy(inputs[EXPORT_SIZE])
    for how in paths:
        path = str(onnx_dir / f"yolov9t_{how}.onnx")
        entry = {"declared": DECLARED[how], "onnx_file": path}
        print(f"\n=== {how}: {DECLARED[how]} ===")
        buf = io.StringIO()
        with warnings.catch_warnings(), redirect_stdout(buf), redirect_stderr(buf):
            warnings.simplefilter("ignore")
            try:
                _export(model, x0, path, how)
                entry["export"] = "ok"
            except Exception as e:  # keep the error, never hide it
                entry["export"] = "FAILED"
                entry["export_error"] = _root_error(e)
        if entry["export"] != "ok":
            print("  export FAILED:", entry["export_error"])
            report["paths"][how] = entry
            continue
        entry["input_dims"] = _input_dims(path)
        print("  export ok, input dims:", entry["input_dims"])

        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        entry["sizes"] = {}
        for h, w in SIZES:
            key = f"{h}x{w}"
            try:
                got = sess.run(None, {name: inputs[(h, w)]})[0]
            except Exception as e:
                entry["sizes"][key] = {"status": "ORT rejected",
                                       "error": f"{type(e).__name__}: {str(e).strip().splitlines()[0][:200]}"}
                print(f"  {key:>9}: ORT rejected (PyTorch: {'also fails' if (h, w) in ref_err else 'works'})")
                continue
            if (h, w) not in ref:
                entry["sizes"][key] = {"status": "ok, but PyTorch fails at this size"}
                print(f"  {key:>9}: ORT ran, PyTorch fails")
                continue
            r = ref[(h, w)]
            box_diff = float(np.abs(r[:, :4] - got[:, :4]).max())
            score_diff = float(np.abs(r[:, 4:] - got[:, 4:]).max())
            d_ref, d_got = report["pytorch"][key], detections(got)
            m = count_matches(d_ref, d_got)
            entry["sizes"][key] = {"status": "ok", "matched": m, "pytorch_dets": len(d_ref),
                                   "onnx_dets": len(d_got), "max_box_diff_px": box_diff,
                                   "max_score_diff": score_diff, "onnx": d_got}
            print(f"  {key:>9}: {m}/{len(d_ref)} match   max box diff {box_diff:.3g} px   max score diff {score_diff:.2g}")
        report["paths"][how] = entry

    out = OUT_DIR / out_name
    out.write_text(json.dumps(report, indent=1))
    print(f"\nwrote {out}")
    return report
