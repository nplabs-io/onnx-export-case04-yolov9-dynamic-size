"""Step 2: the same export with H and W declared as multiples of 32 (the fix),
plus the old exporter for reference. Both are compared with PyTorch."""
from measure import run

if __name__ == "__main__":
    run(["dynamo_multiple_of_32", "legacy"], "fixed.json")
