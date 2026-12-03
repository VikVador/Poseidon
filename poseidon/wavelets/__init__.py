r"""Wavelet flow matching: emulation of the dynamics in the multi-scale wavelet space (Accarino et al., 2026)."""

__all__ = [
    "WAVELET_FILTERS",
    "SUBBANDS",
]

# fmt: off
#
# ----- Low-pass decomposition filters of the orthonormal Daubechies wavelets (pywt.Wavelet(name).dec_lo)
#
WAVELET_FILTERS = {
    "haar" : [0.7071067811865476, 0.7071067811865476],
    "db2"  : [-0.12940952255126037, 0.2241438680420134, 0.8365163037378079, 0.48296291314453416],
    "db4"  : [-0.010597401785069032, 0.0328830116668852, 0.030841381835560764, -0.18703481171909309,
              -0.027983769416859854, 0.6308807679298589, 0.7148465705529157, 0.2303778133088965],
    "db6"  : [-0.0010773010853084796, 0.004777257510945511, 0.0005538422011614961, -0.03158203931748603,
              0.027522865530305727, 0.09750160558732304, -0.12976686756726194, -0.22626469396543983,
              0.31525035170919763, 0.7511339080210954, 0.49462389039845306, 0.11154074335010947],
}

# ----- Sub-bands of one level of the 2D transform, in the order of the coefficients
#
SUBBANDS = ["LL", "LH", "HL", "HH"]
