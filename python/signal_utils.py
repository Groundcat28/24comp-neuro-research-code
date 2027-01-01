# MATLAB signal processing functions that scipy does not have, or does differently
import numpy as np
from scipy import signal


def bandpass(x, band, fs):
    # bandpass(x, band, fs), filters each column
    # FIR if the signal is long enough, otherwise IIR with filtfilt
    x = np.asarray(x, float)
    lo, hi = band
    nyq = fs / 2
    ripple, atten, steepness = 0.1, 60.0, 0.85  # MATLAB defaults
    width = (0.99 - 0.98 * steepness) * min(lo, nyq - hi)

    numtaps, beta = signal.kaiserord(atten, width / nyq)
    order = numtaps - 1
    order += order % 2
    n = x.shape[0]
    if n >= 2 * order:
        b = signal.firwin(order + 1, [lo - width / 2, hi + width / 2],
                          window=("kaiser", beta), pass_zero=False, fs=fs)
        b = b.reshape((-1,) + (1,) * (x.ndim - 1))
        pad = np.zeros((order // 2,) + x.shape[1:])
        y = signal.oaconvolve(np.concatenate([x, pad]), b, axes=0)
        return y[order // 2:order // 2 + n]  # remove the filter delay

    # MathWorks does not say which IIR design is used, elliptic is a guess
    N, wn = signal.ellipord([lo, hi], [lo - width, hi + width], ripple, atten, fs=fs)
    N = max(1, min(N, n // 6))
    sos = signal.ellip(N, ripple, atten, wn, "bandpass", output="sos", fs=fs)
    return signal.sosfiltfilt(sos, x, axis=0)


def periodogram(x, fs, scaling="density"):
    # periodogram(x, hamming(length(x)), length(x), fs)
    # scaling="spectrum" is the 'power' option
    f, pxx = signal.periodogram(x, fs, window=np.hamming(len(x)),
                                detrend=False, scaling=scaling, axis=0)
    return pxx, f


def pwelch(x, window, overlap, nfft, fs):
    step = 1
    if nfft < window:  # same as MATLAB wrapping the window to nfft samples
        step = window // nfft
    f, pxx = signal.welch(x, fs, window=np.hamming(window), nperseg=window,
                          noverlap=overlap, nfft=nfft * step, detrend=False,
                          axis=0)
    return pxx[::step], f[::step]


def stft(x, fs):
    # defaults of stft(x, fs): hann window of 128, 75% overlap, centered
    x = np.ravel(x)
    frames = np.lib.stride_tricks.sliding_window_view(x, 128)[::32]
    s = np.fft.fft(frames * signal.windows.hann(128, sym=False), axis=1)
    k = np.arange(-63, 65)
    t = (np.arange(len(frames)) * 32 + 64) / fs
    return s[:, k].T, k * fs / 128, t


def plot_stft(x, fs, ax):
    s, f, t = stft(x, fs)
    power = 10 * np.log10(np.abs(s) ** 2 + np.finfo(float).tiny)
    im = ax.pcolormesh(t, f, power, shading="nearest")
    ax.figure.colorbar(im, ax=ax, label="Magnitude (dB)")
    ax.set_title("Short-Time Fourier Transform")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")


def isoutlier(x):
    # more than 3 scaled MAD from the median
    dev = np.abs(x - np.median(x))
    return dev > 3 * 1.482602218505602 * np.median(dev)
