"""
One-off script documenting how run_study.py's T_STAR_COARSE dict was
derived: exp7's own quadratic_peak() (unchanged) applied to its coarse
20-point-grid susceptibility data, for every (r, L) in
{0.125,0.2,0.3,0.5} x {128,256,512}. Re-run this if exp7's underlying data
ever changes; the printed dict should be pasted into run_study.py.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "..", "exp7_refined_crossover"))
import analyze_and_plot as ap  # noqa: E402


def main():
    rows = ap.load_all_raw()
    by_rL = ap.aggregate(rows)
    print("T_STAR_COARSE = {")
    for r in ap.R_VALUES:
        for L in ap.L_VALUES:
            d = by_rL[(r, L)]
            t, y, edge = ap.quadratic_peak(d["T"], d["susceptibility_mean"], d["susceptibility_sem"])
            print(f"    ({r}, {L}): {t:.4f},  # chi_max~{y:.1f}, edge={edge}")
    print("}")


if __name__ == "__main__":
    main()
