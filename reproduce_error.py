"""Step 1: export the official YOLOv9t with a dynamic input size using the new
(dynamo) exporter, declared four common ways. All four fail."""
from measure import run

if __name__ == "__main__":
    run(["dynamo_auto", "dynamo_dynamic", "dynamo_named_dim", "dynamo_dynamic_axes"], "error.json")
