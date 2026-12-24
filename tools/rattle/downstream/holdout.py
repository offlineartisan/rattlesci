"""Calls that were chosen, and committed, before any of them was timed.

The rule: public functions that reach ``scipy.signal``, ``scipy.ndimage`` or ``scipy.interpolate``, at the
package's default settings where it has them, from the packages in ``workloads.py`` (functions not used
there) and from six packages that are new here. No kernel may be tuned against this file. A call that
turns out slower stays in.
"""
import numpy as np

from workloads import eeg, music, picture


def camera8():
    from skimage import data
    return data.camera()  # 512x512, uint8


def ski(call, image=picture):
    def make():
        img = image()
        return lambda: call(img)
    return make


def ski_gaussian8(img):
    from skimage.filters import gaussian
    return gaussian(img, sigma=1)


def ski_sobel(img):
    from skimage.filters import sobel
    return sobel(img)


def ski_threshold(img):
    from skimage.filters import threshold_local
    return threshold_local(img, 35)


def ski_frangi(img):
    from skimage.filters import frangi
    return frangi(img)


def ski_resize(img):
    from skimage.transform import resize
    return resize(img, (400, 400), anti_aliasing=True)


def ski_opening8(img):
    from skimage.morphology import disk, opening
    return opening(img, disk(5))


def ski_gaussian32(img):
    from skimage.filters import gaussian
    return gaussian(img.astype("float32"), sigma=3)


def rosa_preemphasis():
    import librosa
    x = music(30, 22050).astype("float32")
    return lambda: librosa.effects.preemphasis(x)


def rosa_pcen():
    import librosa
    s = librosa.feature.melspectrogram(y=music(30, 22050), sr=22050)
    return lambda: librosa.pcen(s * 2**31)


def rosa_delta():
    import librosa
    m = librosa.feature.mfcc(y=music(30, 22050), sr=22050)
    return lambda: librosa.feature.delta(m)


def mne_notch():
    import mne
    mne.set_log_level("ERROR")
    fs, x = eeg()
    return lambda: mne.filter.notch_filter(x[:16], fs, 50, method="iir")


def mne_morlet():
    import mne
    mne.set_log_level("ERROR")
    fs, x = eeg()
    x = x[None, :8, :10 * fs]
    return lambda: mne.time_frequency.tfr_array_morlet(x, fs, np.arange(4, 40, 4.0), output="power")


def trace():
    import obspy
    rng = np.random.default_rng(4)
    return obspy.Trace(rng.standard_normal(100 * 3600), {"sampling_rate": 100.0})


def obspy_highpass():
    tr = trace()
    return lambda: tr.copy().filter("highpass", freq=1.0).data


def obspy_decimate():
    tr = trace()
    return lambda: tr.copy().decimate(5).data


def nk(kind):
    def make():
        import neurokit2 as nk2
        fs = 250 if kind != "emg" else 1000
        x = getattr(nk2, f"{kind}_simulate")(duration=120, sampling_rate=fs, random_state=5)
        process = getattr(nk2, f"{kind}_process")
        name = {"rsp": "RSP_Clean", "ppg": "PPG_Clean", "emg": "EMG_Clean"}[kind]
        return lambda: process(x, sampling_rate=fs)[0][name].to_numpy()
    return make


def spike(name, **options):
    def make():
        import spikeinterface.core as sc
        import spikeinterface.preprocessing as sp
        x = np.random.default_rng(2).standard_normal((30000 * 5, 32)).astype("float32")
        rec = sc.NumpyRecording([x], 30000)
        return lambda: getattr(sp, name)(rec, **options).get_traces()
    return make


def biosppy_resp():
    import neurokit2 as nk2
    from biosppy.signals import resp
    x = nk2.rsp_simulate(duration=300, sampling_rate=250, random_state=5)
    return lambda: resp.resp(x, 250, show=False)["filtered"]


def heartpy_baseline():
    import heartpy as hp
    import neurokit2 as nk2
    x = nk2.ecg_simulate(duration=60, sampling_rate=250, random_state=5)
    return lambda: hp.remove_baseline_wander(x, 250)


def nilearn_clean():
    from nilearn.signal import clean
    x = np.random.default_rng(6).standard_normal((300, 5000))
    return lambda: clean(x, t_r=2.0, low_pass=0.1, high_pass=0.01)


def nilearn_smooth():
    import nibabel
    from nilearn.image import smooth_img
    x = np.random.default_rng(6).standard_normal((64, 64, 36, 10)).astype("float32")
    img = nibabel.Nifti1Image(x, np.diag([3.0, 3.0, 3.0, 1.0]))
    return lambda: np.asarray(smooth_img(img, 6).dataobj)


def stars(shape=(1024, 1024)):
    """Gaussian spots on a noisy sky."""
    rng = np.random.default_rng(7)
    image = 10 + rng.standard_normal(shape)
    y, x = np.mgrid[-8:9, -8:9]
    spot = np.exp(-(x**2 + y**2) / 8)
    for r, c in rng.integers(10, np.array(shape) - 10, (300, 2)):
        image[r - 8:r + 9, c - 8:c + 9] += 60 * spot
    return image


def phot_background():
    from photutils.background import Background2D
    image = stars()
    return lambda: Background2D(image, (64, 64), filter_size=(3, 3)).background


def phot_daofind():
    from photutils.detection import DAOStarFinder
    image = stars() - 10
    find = DAOStarFinder(threshold=10, fwhm=4.7)

    def call():
        table = find(image)
        names = [n for n in table.colnames if "centroid" in n]
        return np.stack([np.asarray(table[n], dtype=float) for n in sorted(names)])
    return call


def tp_bandpass():
    import trackpy as tp
    image = stars((512, 512))
    return lambda: tp.bandpass(image, 1, 11)


def tp_locate():
    import trackpy as tp
    image = stars((512, 512))
    return lambda: tp.locate(image, 11)[["y", "x", "mass"]].to_numpy()


def sm_arma():
    from statsmodels.tsa.arima_process import ArmaProcess
    noise = np.random.default_rng(8).standard_normal(100_000)
    process = ArmaProcess([1, -0.75, 0.25], [1, 0.65, 0.35])
    return lambda: process.generate_sample(noise.size, distrvs=lambda size: noise)


def sm_bkfilter():
    from statsmodels.tsa.filters.bk_filter import bkfilter
    x = np.random.default_rng(8).standard_normal(100_000).cumsum()
    return lambda: bkfilter(x)


def xr_interp():
    import xarray as xr
    x = np.random.default_rng(9).standard_normal((180, 360))
    field = xr.DataArray(x, {"lat": np.linspace(-89.5, 89.5, 180), "lon": np.arange(360.0)}, ("lat", "lon"))
    lat, lon = np.linspace(-89, 89, 720), np.linspace(0, 359, 1440)
    return lambda: field.interp(lat=lat, lon=lon).values


def antropy_entropy():
    import antropy
    x = eeg()[1][:16]
    return lambda: antropy.spectral_entropy(x, 500, method="welch", axis=-1)


HOLDOUT = [
    ("scikit-image", "`gaussian(sigma=1)`, 512x512 uint8", ski(ski_gaussian8, camera8)),
    ("scikit-image", "`gaussian(sigma=3)`, 1024x1024 float32", ski(ski_gaussian32)),
    ("scikit-image", "`sobel()`, 1024x1024", ski(ski_sobel)),
    ("scikit-image", "`threshold_local(35)`, 1024x1024", ski(ski_threshold)),
    ("scikit-image", "`frangi()`, 512x512 uint8", ski(ski_frangi, camera8)),
    ("scikit-image", "`resize()` to 400x400, anti-aliased", ski(ski_resize)),
    ("scikit-image", "`opening(disk(5))`, 512x512 uint8", ski(ski_opening8, camera8)),
    ("librosa", "`effects.preemphasis()`, 30 s", rosa_preemphasis),
    ("librosa", "`pcen()`, 30 s", rosa_pcen),
    ("librosa", "`feature.delta()`, 30 s", rosa_delta),
    ("MNE-Python", "`notch_filter(method='iir')`, 16 ch, 5 min", mne_notch),
    ("MNE-Python", "`tfr_array_morlet()`, 8 ch, 10 s", mne_morlet),
    ("ObsPy", "`Trace.filter(highpass)`, 1 h", obspy_highpass),
    ("ObsPy", "`Trace.decimate(5)`, 1 h", obspy_decimate),
    ("NeuroKit2", "`rsp_process()`, 2 min", nk("rsp")),
    ("NeuroKit2", "`ppg_process()`, 2 min", nk("ppg")),
    ("NeuroKit2", "`emg_process()`, 2 min", nk("emg")),
    ("SpikeInterface", "`highpass_filter()`, 32 ch float32, 5 s", spike("highpass_filter")),
    ("SpikeInterface", "`notch_filter(60)`, 32 ch float32, 5 s", spike("notch_filter", freq=60)),
    ("BioSPPy", "`resp.resp()`, 5 min", biosppy_resp),
    ("HeartPy", "`remove_baseline_wander()`, 1 min", heartpy_baseline),
    ("nilearn", "`signal.clean()` band-pass, 300x5000", nilearn_clean),
    ("nilearn", "`smooth_img(6)`, 64x64x36x10 float32", nilearn_smooth),
    ("photutils", "`Background2D()`, 1024x1024", phot_background),
    ("photutils", "`DAOStarFinder()`, 1024x1024", phot_daofind),
    ("trackpy", "`bandpass()`, 512x512", tp_bandpass),
    ("trackpy", "`locate()`, 512x512", tp_locate),
    ("statsmodels", "`ArmaProcess.generate_sample()`, 100k", sm_arma),
    ("statsmodels", "`bkfilter()`, 100k", sm_bkfilter),
    ("xarray", "2-D `interp()`, 180x360 to 720x1440", xr_interp),
    ("antropy", "`spectral_entropy(welch)`, 16 ch, 5 min", antropy_entropy),
]
