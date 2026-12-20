"""Download the OFFICIAL yolov9t.pt and check its fingerprint (sha256)."""
import hashlib
import urllib.request
from pathlib import Path

URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov9t.pt"
SHA256 = "410e3caca789aa8fec19971c05577616cbb963a416bcd0228171b2dff7f718f7"
OUT = Path("yolov9t.pt")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


if __name__ == "__main__":
    if not OUT.exists():
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, OUT)
    digest = sha256(OUT)
    if digest != SHA256:
        raise SystemExit(f"yolov9t.pt MISMATCH (sha256 {digest[:12]}...), delete it and run again")
    print(f"yolov9t.pt OK (sha256 {digest[:12]}...)")
