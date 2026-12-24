"""The demos in the article. Runs each unchanged library call with rattle off, then on."""
import time

import numpy as np
from scipy import _rattle


def compare(title, call):
    results = {}
    for mode in ("off", "auto"):
        with _rattle.mode(mode):
            before = {n: r.hits for n, r in _rattle.routes().items()}
            call()
            hit = sorted(n for n, r in _rattle.routes().items() if r.hits > before.get(n, 0))
            times = []
            for _ in range(15):
                start = time.perf_counter()
                out = np.asarray(call(), dtype=float)
                times.append(time.perf_counter() - start)
            results[mode] = out, np.median(times) * 1e3
    (a, off), (b, on) = results["off"], results["auto"]
    print(f"{title}\n  off {off:.1f} ms, on {on:.1f} ms, {off / on:.1f}x")
    print(f"  routes: {', '.join(hit)}")
    print(f"  max difference: {np.max(np.abs(a - b)) / np.max(np.abs(a)):.1e} of peak")


print("backend:", _rattle.backend())

import mne
mne.set_log_level("ERROR")
rng = np.random.default_rng(0)
eeg = 1e-5 * rng.standard_normal((64, 500 * 300))
compare("MNE: 64-channel EEG, 1-40 Hz Butterworth, zero phase",
        lambda: mne.filter.filter_data(eeg, 500, 1, 40, method="iir"))

from skimage import data, feature, morphology
img = np.tile(data.camera(), (2, 2)) / 255
compare("scikit-image: Canny edges on 1024x1024",
        lambda: feature.canny(img, sigma=2))
compare("scikit-image: white top-hat on 1024x1024",
        lambda: morphology.white_tophat(img, morphology.footprint_rectangle((15, 15))))
