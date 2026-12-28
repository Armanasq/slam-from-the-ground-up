# Run: set -a; source .env.local; set +a; python chapters/34-failure-atlas/p9r_cause.py   (a few minutes)
"""Cause of the P9r smoke FAIL after the slamfoundry fixes of 2026-12-20: on the smoke's third held-out segment (V2_02,
k0 320, 100 keyframes) the clean run's outer-image residual median fell to 0.008 px (radial ratio 0.02). A/B on the
same segment with the same centred IMU hold: chapter 20's window as now (exact marginalisation) against the window
with the marginalisation as it was before the fix, in the parent of commit 02608d8 (continuing tracks re-created), and the share of outer-image
residuals below 1e-3 px (observations fitted exactly)."""
import subprocess, numpy as np
from slamfoundry import faults, vio

vio.Window.__init__.__defaults__ = vio.Window.__init__.__defaults__[:-1] + (False,)      # fej=False: the window of that day had no first estimates

old_src = subprocess.run(["git", "show", "02608d8^:slamkit/vio.py"], capture_output=True, text=True, check=True).stdout
i = old_src.index("    def marginalize(self):"); j = old_src.index("    def flush(self):", i)
ns = dict(vars(vio)); exec("class _Old:\n" + old_src[i:j], ns)
new_marg = vio.Window.marginalize


def stats(tag):
    c = faults.segment("V2_02_medium", 320, 100)
    o = faults.run(c, cache=False)
    ro, ri = o["res_out"][20:], o["res_in"][20:]
    print(f"{tag}: res_out median {np.nanmedian(ro):.4f} px, res_in median {np.nanmedian(ri):.4f} px, "
          f"ratio {np.nanmedian(ro) / np.nanmedian(ri):.3f}; keyframes with res_out < 1e-3 px "
          f"{np.mean(ro[np.isfinite(ro)] < 1e-3):.2f}; ATE {1e3 * o['truth']['ate_m']:.1f} mm", flush=True)


stats("exact marginalisation (now)")
vio.Window.marginalize = ns["_Old"].marginalize
stats("re-created tracks (before)")
vio.Window.marginalize = new_marg
