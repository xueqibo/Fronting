"""Apply the FA2 integration diff and inline the two CUDA helpers at its include sites."""

import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKOUT = ROOT / "third_party/flashinfer"
HEADER = Path("include/flashinfer/attention/prefill.cuh")


def render(original: bytes) -> bytes:
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / HEADER
        target.parent.mkdir(parents=True)
        target.write_bytes(original)
        subprocess.run(["git", "apply", str(ROOT / "kernels/flashinfer.patch")], cwd=folder, check=True)
        code = target.read_bytes()
    for name in ("blasst_helpers.cuh", "our_candidates.cuh"):
        include = f'#include "{name}"\n'.encode()
        if code.count(include) != 1:
            raise ValueError(f"Missing or repeated {name} in FA2 patch")
        code = code.replace(include, (ROOT / "kernels" / name).read_bytes())
    return code


if __name__ == "__main__":
    original = subprocess.check_output(["git", "show", f"HEAD:{HEADER}"], cwd=CHECKOUT)
    updated = render(original)
    path = CHECKOUT / HEADER
    if path.read_bytes() not in (original, updated):
        raise SystemExit(
            f"Existing modifications in {path}. Save them and restore the upstream header before setup."
        )
    path.write_bytes(updated)
