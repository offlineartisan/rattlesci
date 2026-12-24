"""A second holdout, chosen and committed after the kernels were frozen, and before any of it was timed.

The timings of ``holdout.py`` helped to motivate one more kernel change (no signal-sized or image-sized
temporaries), so that set no longer shows how the kernels do on calls they were not tuned for. This one does.
The rule is the same, with functions used in neither other set and three packages that are new here. No
kernel or route may change because of these timings. If one does, this set stops being a holdout too.
"""
import numpy as np

from holdout import ski
from workloads import eeg, music


def ski_meijering(img):
    from skimage.filters import meijering
    return meijering(img, sigmas=(1, 3), black_ridges=False)


def ski_dog(img):
    from skimage.filters import difference_of_gaussians
    return difference_of_gaussians(img, 2, 10)


def ski_doh(img):
    from skimage.feature import blob_doh
    return blob_doh(img, max_sigma=10, num_sigma=5, threshold=.005)


def ski_shi_tomasi(img):
    from skimage.feature import corner_shi_tomasi
    return corner_shi_tomasi(img)


def ski_shape_index(img):
    from skimage.feature import shape_index
    return shape_index(img)


def ski_ssim(img):
    from skimage.metrics import structural_similarity
    return structural_similarity(img, np.roll(img, 1, 0), data_range=1.0, full=True)[1]


def ski_rescale(img):
    from skimage.transform import rescale
    return rescale(img, 1.5, order=3)


def ski_pyramid(img):
    from skimage.transform import pyramid_reduce
    return pyramid_reduce(img)


def ski_flow(img):
    from skimage.registration import optical_flow_ilk
    return optical_flow_ilk(img[:256, :256], np.roll(img[:256, :256], 1, 0))


def rosa_tempo():
    import librosa
    x = music(30, 22050)
    return lambda: librosa.beat.beat_track(y=x, sr=22050, units="frames")[1]


def rosa_resample():
    import librosa
    x = music(30, 22050)
    return lambda: librosa.resample(x, orig_sr=22050, target_sr=16000, res_type="polyphase")


def rosa_deemphasis():
    import librosa
    x = music(30, 22050)
    return lambda: librosa.effects.deemphasis(x)


def mne_hilbert():
    import mne
    mne.set_log_level("ERROR")
    fs, x = eeg()
    info = mne.create_info(8, fs, "eeg")
    raw = mne.io.RawArray(x[:8], info)
    return lambda: raw.copy().apply_hilbert(envelope=True).get_data()


def mne_multitaper():
    import mne
    mne.set_log_level("ERROR")
    fs, x = eeg()
    return lambda: mne.time_frequency.psd_array_multitaper(x[:8, :15000], fs, fmax=100)[0]


def obspy_envelope():
    import obspy
    import obspy.signal.filter as osf
    x = np.random.default_rng(14).standard_normal(100 * 1800)
    return lambda: osf.envelope(osf.lowpass_cheby_2(x, 5, 100.0))


def nk_hrv():
    import neurokit2 as nk
    x = nk.ecg_simulate(duration=300, sampling_rate=250, random_state=5)
    peaks = nk.ecg_peaks(x, sampling_rate=250)[0]
    return lambda: nk.hrv_frequency(peaks, sampling_rate=250).to_numpy(float)


def nk_eog():
    import neurokit2 as nk
    x = nk.ecg_simulate(duration=120, sampling_rate=100, random_state=6)
    return lambda: nk.eog_clean(x, sampling_rate=100, method="neurokit")


def spike_gaussian():
    import spikeinterface.core as sc
    import spikeinterface.preprocessing as sp
    x = np.random.default_rng(15).standard_normal((30000 * 5, 32)).astype("float32")
    rec = sc.NumpyRecording([x], 30000)
    return lambda: sp.gaussian_filter(rec, 300, 5000).get_traces()


def statsmodels_decompose():
    from statsmodels.tsa.seasonal import seasonal_decompose
    x = np.random.default_rng(16).standard_normal(100_000).cumsum()
    return lambda: seasonal_decompose(x, period=24).trend


def photutils_peaks():
    from photutils.detection import find_peaks
    x = np.random.default_rng(17).standard_normal((1024, 1024))
    return lambda: np.array(find_peaks(x, 4.0, box_size=11)["peak_value"])


def nilearn_butterworth():
    from nilearn.signal import butterworth
    x = np.random.default_rng(18).standard_normal((300, 5000))
    return lambda: butterworth(x, sampling_rate=0.5, low_pass=0.1, high_pass=0.01, copy=True)


def wfdb_xqrs():
    import neurokit2 as nk
    from wfdb import processing
    x = nk.ecg_simulate(duration=60, sampling_rate=360, random_state=7)

    def call():
        detector = processing.XQRS(sig=x, fs=360)
        detector.detect(verbose=False)
        return detector.qrs_inds
    return call


def wfdb_resample():
    from wfdb import processing
    x = np.random.default_rng(19).standard_normal(360 * 600)
    return lambda: processing.resample_sig(x, 360, 250)[0]


def baseline(name, **settings):
    def make():
        from pybaselines import Baseline
        t = np.linspace(0, 100, 5000)
        rng = np.random.default_rng(20)
        y = 5 + 0.05 * t + 9 * np.exp(-(t - 40) ** 2 / 2) + 0.1 * rng.standard_normal(t.size)
        return lambda: getattr(Baseline(t), name)(y, **settings)[0]
    return make


def yasa_bandpower():
    import yasa
    x = 1e6 * eeg()[1][:8]
    return lambda: yasa.bandpower(x, sf=500).iloc[:, :6].to_numpy(float)


def yasa_moving():
    import yasa
    x = 20 * np.random.default_rng(21).standard_normal(100 * 600)
    return lambda: yasa.moving_transform(x, sf=100, window=0.3, step=0.1, method="rms", interp=True)[1]


HOLDOUT2 = [
    ("scikit-image", "`meijering()`, 1024x1024", ski(ski_meijering)),
    ("scikit-image", "`difference_of_gaussians()`, 1024x1024", ski(ski_dog)),
    ("scikit-image", "`blob_doh()`, 1024x1024", ski(ski_doh)),
    ("scikit-image", "`corner_shi_tomasi()`, 1024x1024", ski(ski_shi_tomasi)),
    ("scikit-image", "`shape_index()`, 1024x1024", ski(ski_shape_index)),
    ("scikit-image", "`structural_similarity()`, 1024x1024", ski(ski_ssim)),
    ("scikit-image", "`rescale(1.5, order=3)`, 1024x1024", ski(ski_rescale)),
    ("scikit-image", "`pyramid_reduce()`, 1024x1024", ski(ski_pyramid)),
    ("scikit-image", "`optical_flow_ilk()`, 256x256", ski(ski_flow)),
    ("librosa", "`beat_track()`, 30 s", rosa_tempo),
    ("librosa", "`resample(polyphase)`, 30 s", rosa_resample),
    ("librosa", "`effects.deemphasis()`, 30 s", rosa_deemphasis),
    ("MNE-Python", "`Raw.apply_hilbert(envelope)`, 8 ch, 5 min", mne_hilbert),
    ("MNE-Python", "`psd_array_multitaper()`, 8 ch, 30 s", mne_multitaper),
    ("ObsPy", "Chebyshev low-pass and `envelope()`, 30 min", obspy_envelope),
    ("NeuroKit2", "`hrv_frequency()`, 5 min", nk_hrv),
    ("NeuroKit2", "`eog_clean()`, 2 min", nk_eog),
    ("SpikeInterface", "`gaussian_filter()`, 32 ch float32, 5 s", spike_gaussian),
    ("statsmodels", "`seasonal_decompose()`, 100k", statsmodels_decompose),
    ("photutils", "`find_peaks()`, 1024x1024", photutils_peaks),
    ("nilearn", "`butterworth()`, 300x5000", nilearn_butterworth),
    ("wfdb", "`XQRS.detect()`, 1 min", wfdb_xqrs),
    ("wfdb", "`resample_sig()`, 10 min", wfdb_resample),
    ("pybaselines", "`mor()`, 5000 points", baseline("mor", half_window=100)),
    ("pybaselines", "`rolling_ball()`, 5000 points", baseline("rolling_ball", half_window=100)),
    ("pybaselines", "`noise_median()`, 5000 points", baseline("noise_median", half_window=100)),
    ("yasa", "`bandpower()`, 8 ch, 5 min", yasa_bandpower),
    ("yasa", "`moving_transform()`, 10 min", yasa_moving),
]
