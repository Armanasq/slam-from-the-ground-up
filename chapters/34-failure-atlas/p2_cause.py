# Run: set -a; source .env.local; set +a; python chapters/34-failure-atlas/p2_cause.py [--smoke]   (seconds)
"""Is P2's hypothesis false or merely untestable after the centred IMU hold (commit 02608d8)?

P2 (validate.py): "clean runs carry chapter 21's zero-order-hold lag": the median clean offset_ms lies in [0.7, 2.9] ms,
i.e. 0.3 to 1.2 times the 2.41 ms effective offset a forward (zero-order) hold puts into the gyro integration.

Test, criteria written before the first run (2026-12-21). Known answer by hand: a rotation rate ramp w(t) = alpha t
about z, sampled every dt from 0 to T = n dt, has angle alpha T^2 / 2. A forward hold sums w_k dt over k < n, which is
alpha dt^2 n (n - 1) / 2, short by alpha T dt / 2: an effective lag (short angle / w(T)) of exactly dt / 2 = 2.5 ms.
A hold centred on each stamp (end cells dt/2) sums to alpha T^2 / 2 exactly: lag 0.
  L1 the preintegration before the fix (slamfoundry/preint.py at 02608d8^) shows a lag within 2.5 +- 0.01 ms
  L2 the preintegration now (slamfoundry.preint) shows |lag| <= 0.01 ms
  M  P2's own derivation redone with today's lag: [0.3, 1.2] x lag_now; P2's statistic resolves its band if the
     clean runs' full range (results.json p2_clean_range_ms) is narrower than the band's lower edge, 0.7 ms
Verdict rule: L1 and L2 and M pass -> the hypothesis is false (the lag it predicts no longer exists, and the statistic
could have seen it); L1 or L2 fail -> stop, the premise is not understood; M fails -> untestable.
Smoke: n = 20 (T = 0.1 s); full: n = 20, 100 and alpha 0.5, 5 rad/s^2."""
import json, subprocess, sys
from pathlib import Path
import numpy as np
from slamfoundry import preint, lie

DT = 0.005
old_src = subprocess.run(["git", "show", "02608d8^:slamkit/preint.py"], capture_output=True, text=True, check=True,
                         cwd=Path(__file__).resolve().parents[2]).stdout
ns = {"__name__": "slamfoundry.preint_old", "__package__": "slamfoundry"}
exec(old_src, ns)


def lag_ms(f, n, alpha, extra):
    t = np.arange(n + extra) * DT
    w = np.zeros((n + extra, 3)); w[:, 2] = alpha * t
    th = lie.log_so3(f(w, np.zeros_like(w), DT, np.zeros(3), np.zeros(3)).dR)[2]
    T = n * DT
    return 1e3 * (alpha * T ** 2 / 2 - th) / (alpha * T)


cases = [(20, 0.5)] if "--smoke" in sys.argv else [(n, a) for n in (20, 100) for a in (0.5, 5.0)]
old = [lag_ms(ns["preintegrate"], n, a, 0) for n, a in cases]        # forward hold: n samples
new = [lag_ms(preint.preintegrate, n, a, 1) for n, a in cases]       # centred hold: n + 1 samples
v = json.loads((Path(__file__).with_name("results.json")).read_text())["values"]
lo, hi = map(float, v["p2_clean_range_ms"].split(" to "))
band = (0.3 * max(new, key=abs), 1.2 * max(new, key=abs))
L1 = all(abs(x - DT / 2 * 1e3) <= 0.01 for x in old)
L2 = all(abs(x) <= 0.01 for x in new)
M = hi - lo < 0.7
print(f"cases (n, alpha) {cases}")
print(f"L1 forward-hold lag {', '.join(f'{x:.4f}' for x in old)} ms (hand {DT / 2 * 1e3:.4f}): {'PASS' if L1 else 'FAIL'}")
print(f"L2 centred-hold lag {', '.join(f'{x:.1e}' for x in new)} ms (hand 0): {'PASS' if L2 else 'FAIL'}")
print(f"M  P2 band redone: [{band[0]:.1e}, {band[1]:.1e}] ms; clean median {v['p2_clean_ms']} ms, range {lo} to {hi} "
      f"(width {hi - lo:.2f} < 0.7): {'PASS' if M else 'FAIL'}")
print("verdict:", "false" if L1 and L2 and M else "stop: premise not understood" if not (L1 and L2) else "untestable")
