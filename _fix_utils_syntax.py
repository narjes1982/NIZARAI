import sys
from pathlib import Path

p = Path(r"E:\NIZARAI\src\python\utils.py")
data = p.read_bytes()

target = b'    "altered facial features, double face, ghosting"'
if data.count(target) != 1:
    raise SystemExit("STOP: Target line is not unique. No change made.")

newline = b"\r\n" if b"\r\n" in data else b"\n"
old = target + newline + newline

if data.count(old) != 1:
    raise SystemExit("STOP: Unexpected surrounding content. No change made.")

new = target + newline + b")" + newline + newline
p.write_bytes(data.replace(old, new, 1))

print("PATCH_OK: Added exactly one closing parenthesis.")
