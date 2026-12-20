# ONNX export case 04: YOLOv9t crashes the new exporter when the input size is dynamic

![YOLOv9t: dynamo export crashes; with H and W declared as multiples of 32 every size matches PyTorch](docs/case04_before_after.png)

The official, unmodified `yolov9t.pt` is exported to ONNX with the new PyTorch
exporter (`torch.onnx.export(..., dynamo=True)`, the default in torch 2.11) and
a dynamic input height and width. The export crashes with a math error that
says nothing about the model. No ONNX file is written. Telling the exporter
one true fact about YOLO inputs, that height and width are multiples of 32,
fixes it, and the exported model matches PyTorch at every size tested.

## Symptom

Four common ways to declare a dynamic height and width. All four crash with
the same error:

| `torch.onnx.export(..., dynamo=True, ...)` | Result |
|---|---|
| `dynamic_shapes={"x": {2: Dim.AUTO, 3: Dim.AUTO}}` | **export fails** |
| `dynamic_shapes={"x": {2: Dim.DYNAMIC, 3: Dim.DYNAMIC}}` | **export fails** |
| `dynamic_shapes={"x": {2: Dim("height"), 3: Dim("width")}}` | **export fails** |
| `dynamic_axes={"images": {2: "height", 3: "width"}}` | **export fails** |

```
NotImplementedError: The inequality, Eq((((x/4)//2)) - 4*(((x/4)//8)), 0),
cannot be solved using solve_univariate_inequality.
```

The message comes from `sympy`, the math library the exporter uses
internally. It does not name a layer, a line of model code or a way out. The
exact expression can change from run to run (a clean re-run printed
`Eq((((x/4)//4)) - 2*(((x/4)//8)), 0)`); the error is the same.

## Fix

```python
from torch.export import Dim

h = 32 * Dim("h", min=1, max=64)   # height = 32, 64, ..., 2048
w = 32 * Dim("w", min=1, max=64)   # width  = 32, 64, ..., 2048
torch.onnx.export(model, (x,), "yolov9t.onnx", dynamo=True,
                  dynamic_shapes={"x": {2: h, 3: w}})
```

One change, in the export call only. The model is not touched.

## Result after the fix

Exported once at 640 x 640, then run by ONNX Runtime at other sizes and
compared with PyTorch on the same input tensor:

| Input size (H x W) | Boxes matching PyTorch | Max box difference |
|---|---|---|
| 640 x 640 | 5/5 | 0.002 px |
| 480 x 640 | 5/5 | 0.006 px |
| 640 x 480 | 5/5 | 0.001 px |
| 320 x 320 | 5/5 | 0.001 px |
| 1280 x 1280 | 6/6 | 0.006 px |
| 500 x 500 (not a multiple of 32) | rejected by ONNX Runtime | PyTorch rejects it too |

The ONNX input shape is `[1, 3, '32*h', '32*w']`. The old exporter
(`dynamo=False`) gives the same numbers, within 0.001 px.

The 500 x 500 row shows the fix takes nothing away: YOLOv9t itself only runs on
multiples of 32. PyTorch fails there with *"Sizes of tensors must match ...
Expected size 30 but got size 31"*.

## Checked on a second machine

The same scripts were run on Windows (Python 3.11, torch 2.11.0+cpu,
onnxruntime 1.27.0): the four exports fail with the same error, and the fixed
model gives 5/5, 5/5, 5/5, 5/5 and 6/6 matches at the five sizes above (max box
difference 0.009 px). 500 x 500 is rejected there too.

The fixed ONNX was also checked with EdgeForge, our ONNX export and validation
toolkit, on that Windows machine: `onnx.checker` (full check) passed, it ran on
ONNX Runtime, and PyTorch vs ONNX parity passed at 640 x 640 and at a second
size, 480 x 960 (max box difference 0.0009 px).

## Root cause

YOLOv9t shrinks the image several times by 2 and later enlarges it again and
joins (concatenates) feature maps of the same size. They only line up when the
height and width are multiples of 32. The exporter notices this while tracing
and writes it down as a condition on the input size, in the form above. When it
then tries to turn that condition into a simple rule it can check, its solver
does not support this kind of rounding-down expression and raises
`NotImplementedError`. The crash happens inside the exporter's bookkeeping, not
in the model.

Declaring the size as `32 * Dim(...)` makes the condition true by definition,
so there is nothing left to solve.

## Why it is easy to hit and hard to read

- `dynamo=True` is the default in torch 2.11, so a plain
  `torch.onnx.export(model, ...)` with a dynamic size takes this path.
- The error is a math message with no pointer to the model or the fix.
- Exporting at a fixed size (no dynamic height/width) works, also with
  `dynamo=True`. The crash only appears once the size is declared dynamic.
- Ultralytics' own `yolo export format=onnx dynamic=True` does **not** hit it
  today: in ultralytics 8.4.250 it calls the old exporter (`dynamo=False`).
  Any code that calls `torch.onnx.export` directly with the default exporter
  does.
- In the same environment, randomly initialized yolov9c, yolo11n and yolo26n
  exported with `Dim.DYNAMIC` without this error. Seen only with yolov9t.

Related upstream report: [pytorch/pytorch#199683](https://github.com/pytorch/pytorch/issues/199683).

## Reproduce

Windows (PowerShell), Python 3.11. CPU only, no GPU needed.

```
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python get_weights.py
.\.venv\Scripts\python reproduce_error.py
.\.venv\Scripts\python export_fixed.py
.\.venv\Scripts\python make_visual.py
```

On Linux/macOS use `.venv/bin/python` instead of `.\.venv\Scripts\python`.

| File | What it does |
|---|---|
| `model.py` | loads the official `yolov9t.pt`, unmodified, ready for export |
| `get_weights.py` | downloads `yolov9t.pt` and checks its sha256 |
| `measure.py` | exports with each way of declaring the size, compares PyTorch vs ONNX Runtime at six sizes |
| `reproduce_error.py` | the four failing exports, writes `results/error.json` |
| `export_fixed.py` | the fix (and the old exporter for reference), writes `results/fixed.json` |
| `make_visual.py` | draws `docs/` image **only** from `results/*.json` |
| `yolo_post.py` | letterbox, confidence filter, NMS and box matching (shared by both sides) |
| `results/` | raw measurements from the run that produced the numbers above |

## Limits

- Measured on one photo (`bus.jpg`, shipped with ultralytics), one model
  (yolov9t), on CPU (numbers in `results/`: Linux, Python 3.11, torch 2.11.0, onnxruntime 1.27.0,
  onnx 1.24.0, opset 18, ultralytics 8.4.250). Not measured on GPU, TensorRT
  or a device. Repeated on Windows with the same
  versions (see above). Other torch versions may behave differently.
- Box matching uses confidence 0.25, class-wise NMS IoU 0.45, match IoU 0.5.
- The range 32..2048 is a choice. Widen `max` if you need larger inputs.

## License

AGPL-3.0, because the code depends on ultralytics (AGPL-3.0).
