# Chapter 19 ledger

No check has failed, in the smoke run (2026-12-17, first 10 s of the V2_01 flight) or in the full run (2026-12-17,
515 intervals). Nothing is open.

Changes after the first full run, none to a check or threshold: diagnostic values (not checks) were added for the
J_r(theta) mapping (medians over all 0.5 s intervals replaced a value from the first interval only) and for the sign
of J_r^-1 printed just below Forster et al. eq. 9. Smoke and full run were repeated after the change; both pass.

Changes after looking at the rendered page, none to a check or threshold: figure labels moved into legends (they
overlapped the curves), the tilt angle in the residual figure is read from chapter 01's results.json instead of a typed
0.54, and the interactive readout interpolates the curves in log-log the way validate.py does (it showed the nearest
grid point, 0.60 sigma at the EuRoC bias against 0.55 in the table). Smoke and full run were repeated after the change.
