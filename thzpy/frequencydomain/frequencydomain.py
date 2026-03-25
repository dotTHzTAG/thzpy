"""Implements public functions for frequency-domain processing.

Where user access to private functions is required they are
exposed here via public functions.
"""

import numpy as np
from ..transferfunctions._transmission import _amaxd
from .._unitchecks import _check_thickness


def find_dynamic_range(baseline, frequencies,
                       refractive_index,
                       snr=70,
                       absorption_coefficient=None,
                       thickness=None,
                       mode="boundaries",
                       thickness_unit="mm"):
    """Find the dynamic range or derived absorption limits for a material.

    Calculates the maximum measurable absorption that can be measured for a
    given spectrometer configuration and material refractive index. This is
    done by transforming the waveform of the spectrometer baseline and scaling
    it to the noise floor / cutoff level of the instrument.

    Depending on the selected mode, the function returns either:
    - the dynamic-range spectrum,
    - the maximum measurable absorption coefficient,
    - the maximum measurable absorption-thickness product,
    - or a list of frequency regions outside the dynamic range.

    Parameters
    ----------
    baseline : array_like
        The baseline waveform. Should take the form of a 2D array containing
        field amplitude and time data.
    frequencies : array_like
        Frequency axis corresponding to the refractive index and returned
        spectra.
    refractive_index : array_like
        The refractive index of the sample of interest.
        Must align with the values of `frequencies` provided.
    snr : float, optional
        The signal-to-noise ratio / cutoff level used internally by the
        dynamic-range calculation, in decibels.
        Default is 70.
    absorption_coefficient : array_like, optional
        The absorption coefficient used to check dynamic-range boundaries.
        Must align with the values of `frequencies` provided.
    thickness : float, optional
        Thickness of the sample.
    mode : {"boundaries", "amax", "amaxd", "dr"}, optional
        Output mode for the function.

        - "boundaries": returns frequency regions outside the dynamic range
        - "amax": returns maximum measurable absorption coefficient
        - "amaxd": returns maximum measurable absorption-thickness product
        - "dr": returns the frequency-dependent dynamic-range spectrum

        Default is "boundaries".
    thickness_unit : str, optional
        Unit of the `thickness` value.
        Default is "mm".

    Returns
    -------
    boundaries : list of tuples
        Start/stop frequency pairs ``(start_freq, stop_freq)`` for regions
        outside the dynamic range. Returned when ``mode="boundaries"``.
    amax : ndarray
        2D array containing maximum measurable absorption coefficient and
        frequency. Returned when `mode="amax"`.
    amaxd : ndarray
        2D array containing maximum measurable absorption-thickness product
        and frequency. Returned when `mode="amaxd"`.
    dr : ndarray
        2D array containing frequency-dependent dynamic range and frequency.
        Returned when `mode="dr"`.
    """

    frequencies = np.asarray(frequencies)
    refractive_index = np.real(np.asarray(refractive_index))

    # Convert thickness to cm
    if thickness is not None:
        thickness = _check_thickness(thickness, thickness_unit) * 100

    amaxd = _amaxd(baseline, refractive_index, frequencies, snr)

    match mode:
        case "boundaries":
            if absorption_coefficient is None:
                raise ValueError("Absorption coefficient is None")
            if thickness is None:
                raise ValueError("Thickness is None")

            absorption_coefficient = np.asarray(absorption_coefficient)

            # Find the boundaries between regions above/below the DR
            amax = amaxd / thickness
            regions = np.less_equal(absorption_coefficient, 0.8 * amax)
            boundaries = np.where(regions[:-1] != regions[1:])[0] + 1

            # Make sure the boundaries include the spectrum start/end
            boundaries = np.insert(boundaries, 0, 0)
            length = len(regions) - 1
            if boundaries[-1] != length:
                boundaries = np.append(boundaries, length)

            # Create a list of start/stop frequencies for areas below the DR
            below_dr = []
            for i in range(len(boundaries) - 1):
                start_index = boundaries[i]
                stop_index = boundaries[i + 1]
                if not regions[start_index]:
                    below_dr.append((frequencies[start_index],
                                     frequencies[stop_index]))
            return below_dr

        case "amax":
            if thickness is None:
                raise ValueError("Thickness is None")
            return np.vstack((amaxd / thickness, frequencies))

        case "amaxd":
            return np.vstack((amaxd, frequencies))

        case "dr":
            # From:
            # amaxd = 2 * ln( DR * 4n / (n+1)^2 )
            # => DR = exp(amaxd / 2) * (n+1)^2 / (4n)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                dr = np.exp(amaxd / 2) * ((refractive_index + 1) ** 2) / (4 * refractive_index)
            return np.vstack((dr, frequencies))

        case _:
            raise ValueError(
                "Invalid mode. Expected one of: "
                "'boundaries', 'amax', 'amaxd', 'dr'."
            )