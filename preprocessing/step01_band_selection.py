"""
Step 1. Input and band selection.

Keeps the bands inside the wavelength range set per camera in config band_selection (inclusive).
"""


def band_mask(wavelengths, low, high):
    return (wavelengths >= low) & (wavelengths <= high)
