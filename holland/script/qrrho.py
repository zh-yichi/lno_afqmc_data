'''
Grimme's quasi-RRHO vibrational entropy, on top of pyscf.hessian.thermo.thermo.

    S. Grimme, Chem. Eur. J. 18, 9955 (2012)

The harmonic entropy of a low-frequency mode diverges as omega -> 0, so each mode is
interpolated between the harmonic-oscillator entropy S_V and a free-rotor entropy S_R
with the same moment of inertia mu = h / (8 pi^2 nu):

    S_i  = w_i S_V,i + (1 - w_i) S_R,i        w_i = 1 / (1 + (omega_0 / omega_i)^4)
    S_R  = R (1/2 + ln[(8 pi^3 mu' k T / h^2)^(1/2)])       mu' = mu B_av / (mu + B_av)

with omega_0 = 100 cm^-1 and B_av = 1e-44 kg m^2, as in the paper (and ORCA / xtb).
Only the entropy is changed; ZPE and the thermal energy stay harmonic.  PySCF has no
quasi-RRHO option (pyscf 2.14).
'''

import numpy
from pyscf.data import nist

CUTOFF = 100.       # omega_0 [cm^-1]
B_AV = 1e-44        # average molecular moment of inertia [kg m^2]


def vib_entropy(freq_au, temperature, cutoff=CUTOFF, b_av=B_AV):
    '''Per-mode harmonic and quasi-RRHO entropies [Eh/K] of the real frequencies.

    freq_au are the frequencies returned by thermo.harmonic_analysis (freq_info['freq_au']);
    imaginary modes are dropped, as in thermo.thermo.

    Returns (freq_wn, S_harm, S_qrrho, weight), one entry per real mode.
    '''
    kB, h = nist.BOLTZMANN, nist.PLANCK
    R_Eh = kB / nist.HARTREE2J
    au2hz = (nist.HARTREE2J / (nist.ATOMIC_MASS * nist.BOHR_SI**2))**.5 / (2 * numpy.pi)

    freq_au = numpy.asarray(freq_au)
    nu = freq_au.real[freq_au.real > 0] * au2hz                  # Hz
    freq_wn = nu / (nist.LIGHT_SPEED_SI * 100)                    # cm^-1

    rt = h * nu / (kB * temperature)
    S_harm = R_Eh * (rt / numpy.expm1(rt) - numpy.log(-numpy.expm1(-rt)))

    mu = h / (8 * numpy.pi**2 * nu)
    mu_eff = mu * b_av / (mu + b_av)
    S_rot = R_Eh * (.5 + numpy.log((8 * numpy.pi**3 * mu_eff * kB * temperature / h**2)**.5))

    weight = 1 / (1 + (cutoff / freq_wn)**4)
    S_qrrho = weight * S_harm + (1 - weight) * S_rot
    return freq_wn, S_harm, S_qrrho, weight


def thermo_qrrho(thermo_info, freq_au, cutoff=CUTOFF, b_av=B_AV):
    '''Copy of the thermo.thermo result with S_vib, G_vib, S_tot and G_tot replaced by
    their quasi-RRHO values.  The harmonic entropy is kept as S_vib_rrho.'''
    T = thermo_info['temperature'][0]
    S_vib = vib_entropy(freq_au, T, cutoff, b_av)[2].sum()

    res = dict(thermo_info)
    dS = S_vib - thermo_info['S_vib'][0]
    res['S_vib_rrho'] = thermo_info['S_vib']
    res['qrrho_cutoff'] = (cutoff, 'cm^-1')
    res['S_vib'] = (S_vib, 'Eh/K')
    res['S_tot'] = (thermo_info['S_tot'][0] + dS, 'Eh/K')
    res['G_vib'] = (thermo_info['G_vib'][0] - T * dS, 'Eh')
    res['G_tot'] = (thermo_info['G_tot'][0] - T * dS, 'Eh')
    return res
