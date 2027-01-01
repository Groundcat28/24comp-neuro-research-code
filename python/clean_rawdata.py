# Python version of the EEGLAB functions used in the MATLAB scripts: firfilt,
# eeg_interp and the clean_rawdata plugin (EEGLAB 2023.1).
#
# Translated from the original code by Christian Kothe and others, SCCN, UC San Diego,
# released under the GNU GPL, which also applies to this file. asr_process is
# Copyright (C) 2013 The Regents of the University of California, for educational,
# research and non-profit use, see ASR_NOTICE.txt.
#
# data is channels x samples, and only 128 Hz is supported.
import numpy as np
from scipy import linalg, signal
from scipy.interpolate import PchipInterpolator
from scipy.special import eval_legendre, gamma, gammaincinv

# filter from asr_calibrate for 128 Hz
ASR_B = np.array([1.1027301639165037, -2.0025621813611867, 0.8942119516481342,
                  0.1549979524226999, 0.0192366904488084, 0.1782897770278735,
                  -0.5280306696498717, 0.2913540603407520, -0.0262209802526358])
ASR_A = np.array([1.0, -1.1042042046423233, -0.3319558528606542,
                  0.5802946221107337, -0.0010360013915635, 0.0382167091925086,
                  -0.2609928034425362, 0.0298719057761086, 0.0935044692959187])
MAX_MEM = 64 * 1024 * 1024  # EEGLAB default, sets the number of blocks


def mround(x):
    # MATLAB rounds 0.5 up, numpy rounds it to even
    return np.floor(np.asarray(x) + 0.5).astype(int)


def mrange(start, step, stop):
    # start:step:stop
    n = int(np.floor((stop - start) / step + 1e-10)) + 1
    return start + step * np.arange(max(n, 0))


# ---------- pop_eegfiltnew ----------
def eegfiltnew(data, fs, lo, hi, notch):
    # pop_eegfiltnew(EEG, lo, hi, [], notch)
    nyq = fs / 2
    if notch:
        max_df = (hi - lo) / 2
        df = min(max(max_df * 0.25, 2), max_df)
        cutoff = np.array([lo + df / 2, hi - df / 2])
    else:
        max_df = min(lo, nyq - hi)
        df = min(max(lo * 0.25, 2), max_df)
        cutoff = np.array([lo - df / 2, hi + df / 2])
    order = int(np.ceil(3.3 / (df / fs) / 2) * 2)
    print(f"{order + 1} point {'bandstop (notch)' if notch else 'bandpass'} "
          f"filter, -6 dB at {cutoff[0]:g} and {cutoff[1]:g} Hz")

    def lowpass(fc):
        m = np.arange(-order // 2, order // 2 + 1)
        b = 2 * fc / fs * np.sinc(2 * fc / fs * m) * np.hamming(order + 1)
        return b / b.sum()

    delta = np.zeros(order + 1)
    delta[order // 2] = 1
    b = lowpass(cutoff[0]) + delta - lowpass(cutoff[1])
    if not notch:
        b = delta - b
    padded = np.pad(data, ((0, 0), (order // 2, order // 2)), mode="edge")
    return signal.oaconvolve(padded, b[None, :], mode="valid", axes=1)


# ---------- clean_channels ----------
def flat_channels(data, fs, max_seconds=5):
    bad = np.zeros(len(data), bool)
    for c, x in enumerate(data):
        flat = np.abs(np.diff(x)) < 20 * np.finfo(float).eps
        edges = np.flatnonzero(np.diff(np.r_[False, flat, False].astype(int)))
        if len(edges):
            bad[c] = (edges[1::2] - edges[::2]).max() > max_seconds * fs
    return np.zeros(len(data), bool) if bad.all() else bad


def _spline_weights(src, dest):
    # sphericalSplineInterpolate
    src = src / np.linalg.norm(src, axis=0)
    dest = dest / np.linalg.norm(dest, axis=0)

    def g(cos):
        n = np.arange(1, 61)  # later terms are below 1e-12
        terms = eval_legendre(n, np.clip(cos, -1, 1)[..., None])
        return (terms * (2 * n + 1) / (n * n + n) ** 4.0).sum(-1) / (4 * np.pi)

    k = src.shape[1]
    c = np.ones((k + 1, k + 1))
    c[:k, :k] = g(src.T @ src) + 1e-5 * np.eye(k)
    c[k, k] = 0
    design = np.c_[g(dest.T @ src), np.ones(dest.shape[1])]
    return design @ np.linalg.pinv(c)[:, :-1]


def noisy_channels(data, fs, xyz, min_corr, line_crit, max_broken=0.5,
                   num_samples=50):
    # clean_channels: finds channels with line noise, or that do not correlate with
    # what the other channels predict
    nch, n = data.shape
    nfft = 512
    knots = mround(np.array([0, 2 * 45 / fs, 2 * 50 / fs, 1]) * nfft)
    f = np.arange(nfft + 1)
    gain = PchipInterpolator(knots, [1, 1, 0, 0])(f)
    spec = gain * np.exp(-50j * np.pi * f / nfft)
    b = np.fft.irfft(spec, 2 * nfft)[:101] * np.hamming(101)

    w = len(b)
    x = data.T
    low = np.concatenate([2 * x[0] - x[w:0:-1], x, 2 * x[-1] - x[-2:-w - 2:-1]])
    for _ in range(2):
        low = signal.lfilter(b, 1, low, axis=0)[::-1]
    low = low[w:-w]

    def mad(a):
        return np.median(np.abs(a - np.median(a, axis=0)), axis=0)

    noisiness = mad(x - low) / mad(low)
    z = (noisiness - np.median(noisiness)) / (mad(noisiness) * 1.4826)

    # predict every channel from random subsets of channels
    # seed 5489 gives the same random numbers as rng('default') in MATLAB
    rng = np.random.RandomState(5489)
    size = int(mround(0.25 * nch))
    weights = np.zeros((num_samples, nch, nch))
    for k in range(num_samples - 1, -1, -1):
        pool, subset = list(range(nch)), []
        while len(subset) < size:
            subset.append(pool.pop(int(mround((len(pool) - 1) * rng.rand()))))
        weights[k][subset] = _spline_weights(xyz[:, subset], xyz).T

    wlen = 5 * fs
    bad_windows = np.zeros(nch)
    for o in range(0, n - wlen, wlen):
        xx = low[o:o + wlen]
        yy = np.sort(xx @ weights, axis=0)[num_samples // 2 - 1]
        corr = (xx * yy).sum(0) / np.sqrt((xx ** 2).sum(0) * (yy ** 2).sum(0))
        bad_windows += corr < min_corr
    removed = (bad_windows * wlen > n * max_broken) | (z > line_crit)
    if removed.mean() > 0.75:
        raise RuntimeError(
            "more than 75% of the channels are bad (EEGLAB would use "
            "clean_channels_nolocs here, which is not included)")
    return removed


# ---------- ASR ----------
def fit_eeg_distribution(x, min_clean=0.25, max_dropout=0.1):
    # mean and standard deviation of the clean part of x
    lo, hi = 0.022, 0.6
    x = np.sort(np.ravel(x))
    n = len(x)
    shapes = []
    for beta in mrange(1.7, 0.15, 3.5):
        bounds = np.array([-gammaincinv(1 / beta, 1 - 2 * lo),
                           gammaincinv(1 / beta, 2 * hi - 1)])
        bounds = np.sign(bounds) * np.abs(bounds) ** (1 / beta)
        shapes.append((beta, bounds))
    width = hi - lo
    starts = mround(n * mrange(lo, 0.01, lo + max_dropout))
    x = x[np.arange(mround(n * width))[:, None] + starts]
    x1 = x[0].copy()
    x = x - x1
    best = np.inf
    for m in mround(n * (width - mrange(0, 0.01, width * (1 - min_clean)))):
        nbins = int(mround(3 * np.log2(1 + m / 2)))
        h = np.floor(x[:m] * (nbins / x[m - 1])).astype(int)
        h = np.minimum(h, nbins - 1)
        counts = np.stack([np.bincount(c, minlength=nbins) for c in h.T], 1)
        logq = np.log(counts + 0.01)
        for beta, bounds in shapes:
            t = bounds[0] + (np.arange(nbins) + 0.5) / nbins * np.diff(bounds)
            p = np.exp(-np.abs(t) ** beta)
            p = (p / p.sum())[:, None]
            kl = (p * (np.log(p) - logq)).sum(0) + np.log(m)
            i = kl.argmin()
            if kl[i] < best:
                best = kl[i]
                fit = beta, bounds, x1[i], x1[i] + x[m - 1, i]
    beta, bounds, lower, upper = fit
    alpha = (upper - lower) / (bounds[1] - bounds[0])
    mu = lower - bounds[0] * alpha
    return mu, np.sqrt(alpha ** 2 * gamma(3 / beta) / gamma(1 / beta))


def _window_rms(x, starts, n):
    total = np.r_[0, np.cumsum(x ** 2)]
    return np.sqrt(np.maximum(total[starts + n] - total[starts], 0) / n)


def clean_sample_mask(data, fs, max_bad=0.075, z_max=5.5):
    # clean_windows: False for samples in 1 s windows with too much power
    nch, n = data.shape
    starts = mround(mrange(1, fs * (1 - 0.66), n - fs)) - 1
    z = np.empty((nch, len(starts)))
    for c in range(nch):
        rms = _window_rms(data[c], starts, fs)
        mu, sd = fit_eeg_distribution(rms)
        z[c] = (rms - mu) / sd
    z.sort(axis=0)
    mask = np.ones(n, bool)
    for s in starts[z[nch - 1 - int(mround(nch * max_bad))] > z_max]:
        mask[s:s + fs] = False
    print(f"ASR calibration: keeping {100 * mask.mean():.1f}% "
          f"({mask.sum() / fs:.0f} seconds) of the data")
    return mask


def _geometric_median(x, tol=1e-5, max_iter=500):
    y = np.median(x, axis=0)
    for _ in range(max_iter):
        inv = 1 / np.sqrt(((x - y) ** 2).sum(1))
        y, old = inv @ x / inv.sum(), y
        if np.linalg.norm(y - old) / np.linalg.norm(y) < tol:
            break
    return y


def asr_calibrate(x, fs, cutoff):
    nch, n = x.shape
    block = max(10, int(np.ceil(nch * nch * n * 48 / (64 * 2 ** 21))))
    x, zi = signal.lfilter(ASR_B, ASR_A, x, axis=1,
                           zi=np.zeros((nch, len(ASR_A) - 1)))
    x = x.T
    first = np.arange(0, n, block)
    cov = np.zeros((len(first), nch * nch))
    for k in range(block):
        v = x[np.minimum(first + k, n - 1)]
        cov += (v[:, :, None] * v[:, None, :]).reshape(len(first), -1)
    med = _geometric_median(cov / block).reshape(nch, nch)
    mixing = np.real(linalg.sqrtm(med))
    _, v = np.linalg.eigh((mixing + mixing.T) / 2)
    comp = np.abs(x @ v)
    win = int(mround(0.5 * fs))
    if n <= win:
        raise RuntimeError("Not enough clean data to calibrate ASR")
    starts = mround(mrange(1, win * (1 - 0.66), n - win)) - 1
    stats = [fit_eeg_distribution(_window_rms(comp[:, c], starts, win))
             for c in range(nch)]
    threshold = np.array([mu + cutoff * sd for mu, sd in stats])[:, None] * v.T
    return mixing, threshold, zi


def asr_process(data, fs, state, max_dims=0.66):
    # removes components with much more variance than the calibration data
    mixing, threshold, zi = state
    nch, n0 = data.shape
    winlen = max(0.5, 1.5 * nch / fs)
    step = int(np.floor(fs * winlen / 2))
    win = int(mround(winlen * fs))
    ahead = int(mround(winlen / 2 * fs))
    max_dims = int(mround(nch * max_dims))

    tail = 2 * data[:, -1:] - data[:, -2:-ahead - 2:-1]
    head = 2 * data[:, :1] - data[:, ahead:0:-1]
    out = np.concatenate([head, data, tail], axis=1)
    n = n0 + ahead
    x, _ = signal.lfilter(ASR_B, ASR_A, out[:, ahead:], axis=1, zi=zi)

    splits = int(np.ceil(
        (nch * nch * n * 64 + nch * nch * 8 * n / step + nch * n * 16 + n * 40)
        / (MAX_MEM - nch * nch * ahead * 24)))
    splits = min(splits, 10000)
    print(f"ASR: cleaning data in {splits} blocks")
    last_r, last_trivial, eye = np.eye(nch), True, np.eye(nch)
    first = True
    for i in range(splits):
        a, b = i * n // splits, min(n, (i + 1) * n // splits)
        updates = list(range(step, b - a, step)) + [b - a]
        if first:
            updates, first = [1] + updates, False
        last = 0
        for u in updates:
            seg = x[:, max(0, a + u - win):a + u]
            d, v = np.linalg.eigh(seg @ seg.T / win)
            keep = (d < ((threshold @ v) ** 2).sum(0)) | (
                np.arange(1, nch + 1) < nch - max_dims)
            trivial = keep.all()
            r = eye if trivial else (
                mixing @ np.linalg.pinv(keep[:, None] * (v.T @ mixing)) @ v.T)
            if u > last and not (trivial and last_trivial):
                s = slice(a + last, a + u)
                blend = (1 - np.cos(np.pi * np.arange(1, u - last + 1)
                                    / (u - last))) / 2
                out[:, s] = (blend * (r @ out[:, s])
                             + (1 - blend) * (last_r @ out[:, s]))
            last, last_r, last_trivial = u, r, trivial
    return out[:, ahead:ahead + n0]


def clean_artifacts(data, fs, xyz, burst=10, line=4, channel=0.6):
    # returns the cleaned data and which channels were kept
    kept = ~flat_channels(data, fs)
    bad = noisy_channels(data[kept], fs, xyz[:, kept], channel, line)
    kept[np.flatnonzero(kept)[bad]] = False
    data = data[kept]
    state = asr_calibrate(data[:, clean_sample_mask(data, fs)], fs, burst)
    return asr_process(data, fs, state), kept


# ---------- pop_interp ----------
def interpolate_channels(data, kept, xyz):
    # pop_interp with the spherical method
    if kept.all():
        return data
    pos = (xyz / np.linalg.norm(xyz, axis=0)).T
    good, bad = pos[kept], pos[~kept]

    def g(a, b):
        ei = 1 - np.linalg.norm(a[:, None] - b[None], axis=2)
        return sum((2 * n + 1) / (n ** 4 * (n + 1) ** 4) * eval_legendre(n, ei)
                   for n in range(1, 8)) / (4 * np.pi)

    mean = data.mean(0)
    values = np.vstack([data - mean, np.zeros(data.shape[1])])
    coef = np.linalg.pinv(np.vstack([g(good, good), np.ones(len(good))])) @ values
    full = np.empty((len(kept), data.shape[1]))
    full[kept] = data
    full[~kept] = g(bad, good) @ coef + mean
    return full
