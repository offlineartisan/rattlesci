"""Downstream workloads: each package's public API on synthetic data, at ordinary settings.

``workloads.py <config> <scipy dir> <seed> <out>`` times these, ``holdout.py`` and ``holdout2.py`` in one
process, in an order set by the seed. Kernels were tuned after these calls were first timed.
``run.sh`` starts one process per SciPy build and ``report.py`` merges the results.
Inputs are made with rattle off, so every build filters the same samples.
"""
import contextlib
import hashlib
import json
import logging
import os
import random
import resource
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
os.environ.setdefault("MPLBACKEND", "Agg")

REPEATS = int(os.environ.get("REPEATS", 7))
BUDGET = 2.0  # seconds per workload, after the warm-up call


def eeg():
    rng = np.random.default_rng(0)
    fs, n = 500, 500 * 300
    t = np.arange(n) / fs
    return fs, 1e-5 * (rng.standard_normal((64, n)) + np.sin(2 * np.pi * 10 * t))


def music(seconds, fs, channels=1):
    rng = np.random.default_rng(1)
    t = np.arange(seconds * fs) / fs
    tone = sum(np.sin(2 * np.pi * f * t) * np.exp(-3 * (t % 0.5)) for f in (220, 440, 660))
    x = 0.1 * tone[:, None] + 0.02 * rng.standard_normal((t.size, channels))
    return x[:, 0] if channels == 1 else x


def picture():
    from skimage import data
    return np.tile(data.camera(), (2, 2)).astype(float) / 255  # 1024x1024


def mne_iir():
    import mne
    mne.set_log_level("ERROR")
    fs, x = eeg()
    return lambda: mne.filter.filter_data(x, fs, 1, 40, method="iir")


def mne_fir():
    import mne
    mne.set_log_level("ERROR")
    fs, x = eeg()
    return lambda: mne.filter.filter_data(x, fs, 1, 40)


def mne_resample():
    import mne
    mne.set_log_level("ERROR")
    fs, x = eeg()
    return lambda: mne.filter.resample(x, down=2, method="polyphase")


def mne_psd():
    import mne
    mne.set_log_level("ERROR")
    fs, x = eeg()
    return lambda: mne.time_frequency.psd_array_welch(x, fs, fmax=100, n_fft=1024)[0]


def spike_bandpass():
    import spikeinterface.core as sc
    import spikeinterface.preprocessing as sp
    x = np.random.default_rng(2).standard_normal((30000 * 10, 64)).astype("float32")
    rec = sc.NumpyRecording([x], 30000)
    return lambda: sp.bandpass_filter(rec, 300, 6000).get_traces()


def nk_ecg():
    import neurokit2 as nk
    x = nk.ecg_simulate(duration=600, sampling_rate=500, random_state=3)
    return lambda: nk.ecg_process(x, sampling_rate=500)[0]["ECG_Clean"].to_numpy()


def nk_eda():
    import neurokit2 as nk
    x = nk.eda_simulate(duration=600, sampling_rate=250, scr_number=60, random_state=3)
    return lambda: nk.eda_process(x, sampling_rate=250)[0]["EDA_Phasic"].to_numpy()


def biosppy_ecg():
    import neurokit2 as nk
    from biosppy.signals import ecg
    x = nk.ecg_simulate(duration=600, sampling_rate=500, random_state=3)
    return lambda: ecg.ecg(x, 500, show=False)["filtered"]


def heartpy_filter():
    import heartpy as hp
    import neurokit2 as nk
    x = nk.ppg_simulate(duration=600, sampling_rate=250, random_state=3)
    return lambda: hp.filter_signal(x, [0.7, 3.5], 250, order=3, filtertype="bandpass")


def obspy_bandpass():
    import obspy
    rng = np.random.default_rng(4)
    st = obspy.Stream([obspy.Trace(rng.standard_normal(100 * 3600), {"sampling_rate": 100.0})
                       for _ in range(3)])
    return lambda: st.copy().filter("bandpass", freqmin=1, freqmax=20, zerophase=True)[0].data


def obspy_spectral():
    import obspy
    rng = np.random.default_rng(4)
    tr = obspy.Trace(rng.standard_normal(100 * 3600), {"sampling_rate": 100.0})
    return lambda: tr.copy().detrend("linear").taper(0.05).resample(40).data


def loudness():
    import pyloudnorm as pyln
    x = music(180, 48000, 2)
    meter = pyln.Meter(48000)
    return lambda: np.array([meter.integrated_loudness(x)])


def denoise():
    import noisereduce as nr
    x = music(30, 44100)
    return lambda: nr.reduce_noise(y=x, sr=44100)


def rosa_hpss():
    import librosa
    x = music(30, 22050).astype("float32")
    return lambda: librosa.effects.hpss(x)[1]


def rosa_iirt():
    import librosa
    x = music(30, 22050)
    return lambda: librosa.iirt(x)


def rosa_mfcc():
    import librosa
    x = music(30, 22050).astype("float32")
    return lambda: librosa.feature.mfcc(y=x, sr=22050)


def ski(call):
    def make():
        img = picture()
        return lambda: call(img)
    return make


def ski_log(img):
    from skimage.feature import blob_log
    return blob_log(img, max_sigma=10, num_sigma=5, threshold=.1)


def ski_dog(img):
    from skimage.feature import blob_dog
    return blob_dog(img, max_sigma=10, threshold=.1)


def ski_canny(img):
    from skimage.feature import canny
    return canny(img, sigma=2)


def ski_unsharp(img):
    from skimage.filters import unsharp_mask
    return unsharp_mask(img, radius=5, amount=1)


def ski_harris(img):
    from skimage.feature import corner_harris, corner_peaks
    return corner_peaks(corner_harris(img), min_distance=5)


def ski_tophat(img):
    from skimage.morphology import footprint_rectangle, white_tophat
    return white_tophat(img, footprint_rectangle((15, 15)))


def ski_median(img):
    from skimage.filters import median
    return median(img, np.ones((5, 5)))


def ski_watershed(img):
    from scipy import ndimage as ndi
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed
    mask = img > 0.4
    dist = ndi.distance_transform_edt(mask)
    seeds = np.zeros(img.shape, int)
    pts = peak_local_max(dist, min_distance=10, labels=mask.astype(int))
    seeds[tuple(pts.T)] = np.arange(1, len(pts) + 1)
    return watershed(-dist, seeds, mask=mask)


WORKLOADS = [
    ("MNE-Python", "`filter_data(method='iir')`, 64 ch, 5 min", mne_iir),
    ("MNE-Python", "`filter_data()` (default FIR), 64 ch, 5 min", mne_fir),
    ("MNE-Python", "`resample(method='polyphase')`, 64 ch, 5 min", mne_resample),
    ("MNE-Python", "`psd_array_welch()`, 64 ch, 5 min", mne_psd),
    ("SpikeInterface", "`bandpass_filter()`, 64 ch float32, 10 s", spike_bandpass),
    ("NeuroKit2", "`ecg_process()`, 10 min", nk_ecg),
    ("NeuroKit2", "`eda_process()`, 10 min", nk_eda),
    ("BioSPPy", "`ecg.ecg()`, 10 min", biosppy_ecg),
    ("HeartPy", "`filter_signal(bandpass)`, 10 min PPG", heartpy_filter),
    ("ObsPy", "`Stream.filter(bandpass, zerophase)`, 3 ch, 1 h", obspy_bandpass),
    ("ObsPy", "detrend, taper, resample, 1 h", obspy_spectral),
    ("pyloudnorm", "`integrated_loudness()`, 3 min stereo", loudness),
    ("noisereduce", "`reduce_noise()`, 30 s", denoise),
    ("librosa", "`effects.hpss()`, 30 s", rosa_hpss),
    ("librosa", "`iirt()`, 30 s", rosa_iirt),
    ("librosa", "`feature.mfcc()`, 30 s", rosa_mfcc),
    ("scikit-image", "`blob_log()`, 1024x1024", ski(ski_log)),
    ("scikit-image", "`blob_dog()`, 1024x1024", ski(ski_dog)),
    ("scikit-image", "`canny(sigma=2)`, 1024x1024", ski(ski_canny)),
    ("scikit-image", "`unsharp_mask(radius=5)`, 1024x1024", ski(ski_unsharp)),
    ("scikit-image", "Harris corners, 1024x1024", ski(ski_harris)),
    ("scikit-image", "`white_tophat(15x15)`, 1024x1024", ski(ski_tophat)),
    ("scikit-image", "`median(5x5)`, 1024x1024", ski(ski_median)),
    ("scikit-image", "distance transform + watershed, 1024x1024", ski(ski_watershed)),
]


def flatten(value):
    """The call's result as float64 or complex128, which hold every smaller type exactly."""
    array = np.asarray(value)
    return array.astype(complex if array.dtype.kind == "c" else float)


def digest(array):
    return hashlib.sha256(repr(array.shape).encode() + np.ascontiguousarray(array).tobytes()).hexdigest()[:16]


def main():
    config, expected, seed, out = sys.argv[1:5]
    import scipy
    if not scipy.__file__.startswith(expected + os.sep):
        sys.exit(f"{config}: imported {scipy.__file__}, not the SciPy in {expected}")
    try:
        from scipy import _rattle
        backend, mode, routes = _rattle.backend(), _rattle.get_mode(), _rattle.routes
        native = lambda: _rattle.mode("off")
    except ImportError:
        backend, mode, routes = "pypi wheel", "-", dict
        native = contextlib.nullcontext
    from holdout import HOLDOUT
    from holdout2 import HOLDOUT2
    jobs = [(group, *w) for group, calls in (("first", WORKLOADS), ("holdout", HOLDOUT), ("holdout 2", HOLDOUT2))
            for w in calls]
    random.Random(seed).shuffle(jobs)
    result = {"config": config, "scipy": scipy.__version__, "backend": backend, "mode": mode,
              "cpu": sorted(getattr(os, "sched_getaffinity", lambda _: ())(0)), "times": {}, "routes": {}, "digests": {},
              "errors": {}}
    outputs = {}
    preempted = resource.getrusage(resource.RUSAGE_SELF).ru_nivcsw
    for group, package, label, make in jobs:
        key = f"{group}|{package}|{label}"
        try:
            with native():
                call = make()
            before = {n: r.hits for n, r in routes().items()}
            outputs[key] = flatten(call())
            result["digests"][key] = digest(outputs[key])
            result["routes"][key] = {n: r.hits - before.get(n, 0) for n, r in routes().items()
                                     if r.hits > before.get(n, 0)}
            times = []
            while len(times) < REPEATS and (len(times) < 3 or sum(times) < BUDGET):
                start = time.perf_counter()
                call()
                times.append(time.perf_counter() - start)
            result["times"][key] = times
        except Exception as error:
            result["errors"][key] = repr(error)
            print(f"{config}: ERROR {key}: {error!r}", flush=True)
    result["load"] = os.getloadavg()[0]
    result["preempted"] = resource.getrusage(resource.RUSAGE_SELF).ru_nivcsw - preempted
    with open(out + ".json", "w") as file:
        json.dump(result, file, indent=1)
    if not os.path.exists(f"{os.path.dirname(out)}/{config}.npz"):
        np.savez(f"{os.path.dirname(out)}/{config}.npz", **{k.replace("/", "%"): v for k, v in outputs.items()})
    sys.exit(bool(result["errors"]))


if __name__ == "__main__":
    main()
