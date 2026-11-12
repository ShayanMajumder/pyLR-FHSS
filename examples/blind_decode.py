#!/usr/bin/env python3
# Copyright (c) 2026 Shayan Majumder <shayan.majumder2@gmail.com>
# SPDX-License-Identifier: MIT
"""Decode every LR-FHSS packet in a recording, blind: no packet times or hop
frequencies needed. Edit the settings below and run:

    python3 examples/blind_decode.py
"""
import contextlib
import io

import numpy as np
import scipy.signal as sp

import lrfhss

# --------------------------------------------------------------- settings
FILE = 'recording_new_julian/recording_LRFHSS_-70dBRX_500kSamp-136kBW-3HdrRep--narrowGrid-12AD101B_SW.raw'
FS = 500e3               # sample rate of the recording (Hz)
BW_KHZ = 136.72          # LR-FHSS bandwidth
HDR_REPLICAS = 3         # header replicas the transmitter sends
SYNC_WORD = '12AD101B'   # RadioLib's sync word
CARRIER_OFF_HZ = 0       # channel centre relative to the recording's centre
PLOT_DIR = None          # e.g. 'plots' to save one spectrogram per packet

# --------------------------------------------------------------- decode
cfg = lrfhss.config
cfg.CARRIER_OFF = CARRIER_OFF_HZ
cfg.DC_NOTCH_HZ = 50     # default 15 kHz notch would cut hops near DC
cfg.retune(BW_KHZ*1e3, sync_word=SYNC_WORD, hdr_count=HDR_REPLICAS, fs_capture=FS)

iq = lrfhss.load_frontend(FILE)   # complex float32 .raw, or float32 I/Q .wav
opts = lrfhss.DecodeOptions(max_packets=10**6, plot_spectrograms=PLOT_DIR is not None,
                            plot_dir=PLOT_DIR or '.')
with contextlib.redirect_stdout(io.StringIO()):   # hide the decoder's log
    packets = [p for p in lrfhss.decode(iq, opts) if p['crc'] and p['slots']]


def snr_db(p):
    """Packet power over the noise around it, in a 125 kHz reference
    bandwidth. Medians (of 1 ms blocks, of spectra) ignore impulses."""
    a, b = p['slots'][0]['t_start'], p['slots'][-1]['t_end']
    gap = int(0.3*cfg.FS)
    noise = np.concatenate([iq[max(0, a - gap):a], iq[b:b + gap]])
    ms = int(cfg.FS/1000)
    power = lambda x: np.median(np.mean(np.abs(x[:len(x)//ms*ms].reshape(-1, ms))**2, 1))
    f, psd = sp.welch(noise, cfg.FS, nperseg=1024, return_onesided=False, average='median')
    n0 = psd[np.abs(f) < BW_KHZ*500].mean()          # noise per Hz in the channel
    sig = power(iq[a:b]) - power(noise)
    return 10*np.log10(sig/(n0*125e3)) if sig > 0 else float('nan')


# --------------------------------------------------------------- report
print('%.1f s recording, %d packet(s) decoded\n' % (len(iq)/cfg.FS, len(packets)))
for p in sorted(packets, key=lambda p: p['slots'][0]['t_start']):
    data = bytes(p['bytes'])
    print('t=%8.3f s   SNR %6.1f dB   %r' % (p['slots'][0]['t_start']/cfg.FS, snr_db(p), data))
