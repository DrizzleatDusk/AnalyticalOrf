import numpy as np
from scipy.special import expi

C_LIGHT = 299792458.

def _get_Ei(alpha, z1, z2):
    """Calculate Ei items in ORF.
    #TODO: on negative real axis, on 0. 
    
    Parameters
    ----------
    alpha : np.ndarray
        2 * pi * f * d / c. 
    z1 : complex
        Lower bound.
    z2 : complex
        Upper bound.
    """
    z1_alpha = -1j * alpha * z1
    z2_alpha = -1j * alpha * z2
    ans = expi(z2_alpha) - expi(z1_alpha)
    if np.imag(z1) < 0.:
        sign1 = np.sign(np.real(z1))
        sign2 = np.sign(np.real(z2))
        if sign1 != sign2:
            ans -= 2j * sign1 * np.pi
    return ans

def _orfV_oneitem(alpha, delta1, delta2, gamma):
    """One item in ORF_V of oneway tracking.
    
    Parameters
    ----------
    alpha : np.ndarray
        2 * pi * f * d / c.
    delta1 : float
        Angle between d and u1.
    delta2 : float
        Angle between d and u2.
    gamma : float
            Angle between u1 and u2.
    """
    alpha = np.where(alpha, alpha, 1e-20)
    cos_alpha = np.cos(alpha)
    sin_alpha = np.sin(alpha)
    onej_alpha = 1j * alpha
    cos_delta1 = np.cos(delta1)
    cos_delta2 = np.cos(delta2)
    csc2_delta1 = 1./np.sin(delta1)**2
    csc2_delta2 = 1./np.sin(delta2)**2
    cos_gamma = np.cos(gamma)
    sin_gamma = np.sin(gamma)
    
    u = np.sqrt(sin_gamma**2 - cos_delta1**2 - cos_delta2**2 + 
                2 * cos_gamma * cos_delta1 * cos_delta2)
    sigmap = (cos_delta1 + cos_delta2 + 1j*u) / (1 + cos_gamma)
    sigmam = np.conj(sigmap)

    z1 = sigmam - 1
    z2 = sigmam - cos_delta1
    ans1 = _get_Ei(alpha, z1, z2)
    z1 = sigmam - cos_delta2
    z2 = sigmam + 1
    ans1 -= _get_Ei(alpha, z1, z2)
    ans1 *= np.exp(onej_alpha * sigmam)

    z1 = sigmap - cos_delta1
    z2 = sigmap + 1
    ans2 = _get_Ei(alpha, z1, z2)
    z1 = sigmap - 1
    z2 = sigmap - cos_delta2
    ans2 -= _get_Ei(alpha, z1, z2)
    ans2 *= np.exp(onej_alpha * sigmap)

    ans = -4 * np.pi * (1 - cos_gamma) * (ans1 + ans2)

    ans3 = (np.exp(onej_alpha * cos_delta1) * csc2_delta1 + 
            np.exp(onej_alpha * cos_delta2) * csc2_delta2)
    ans3 -= cos_alpha * (csc2_delta1 + csc2_delta2)
    ans3 += cos_alpha - sin_alpha / alpha
    ans3 -= 1j * sin_alpha * (cos_delta1 * csc2_delta1 + cos_delta2 * csc2_delta2)
    ans3 *= -8 * np.pi * u / alpha

    ans += ans3
    return ans
        
def orfV_oneway(freq, delta1, delta2, l1, l2, gamma, d):
    """ORF_V of oneway tracking.
    
    Parameters
    ----------
    freq : float | array_like
        Frequency in [Hz].
    delta1 : float
        Angle between d and u1.
    delta2 : float
        Angle between d and u2.
    l1 : float
        Length of path1.
    l2 : float
        Lenght of path2.
    gamma : float
        Angle between u1 and u2.
    d : float
        Distance between receive points.
    """
    freq = np.atleast_1d(np.asanyarray(freq))
    coef = 2 * np.pi * freq / C_LIGHT
    cos_delta1 = np.cos(delta1)
    cos_delta2 = np.cos(delta2)
    cos_gamma = np.cos(gamma)
    alpha = coef * d

    d_cos_delta1 = d * cos_delta1
    d_cos_delta2 = d * cos_delta2
    l1_cos_gamma = l1 * cos_gamma
    l2_cos_gamma = l2 * cos_gamma

    ans = _orfV_oneitem(alpha, delta1, delta2, gamma)

    d_ = np.sqrt(d**2 + l1**2 + 2 * d * l1 * cos_delta1)
    delta1_ = np.arccos((d_cos_delta1 + l1) / d_)
    delta2_ = np.arccos((d_cos_delta2 + l1_cos_gamma) / d_)
    alpha_ = coef * d_
    coef_beta1 = np.exp(-1j * coef * l1)
    ans -= coef_beta1 * _orfV_oneitem(
                alpha_, delta1_, delta2_, gamma)

    d_ = np.sqrt(d**2 + l2**2 - 2 * d * l2 * cos_delta2)
    delta1_ = np.arccos((d_cos_delta1 - l2_cos_gamma) / d_) 
    delta2_ = np.arccos((d_cos_delta2 - l2) / d_)
    alpha_ = coef * d_
    coef_beta2 = np.exp(1j * coef * l2)
    ans -= coef_beta2 * _orfV_oneitem(
                alpha_, delta1_, delta2_, gamma)
    
    d_ = np.sqrt(d**2 + l1**2 + l2**2 + 2 * l1 * d_cos_delta1
                 - 2 * l2 * d_cos_delta2 - 2 * l1 * l2_cos_gamma)
    delta1_ = np.arccos((d_cos_delta1 + l1 - l2_cos_gamma) / d_)
    delta2_ = np.arccos((d_cos_delta2 - l2 + l1_cos_gamma) / d_)
    alpha_ = coef * d_
    coef_beta3 = coef_beta2 * coef_beta1 
    ans += coef_beta3 * _orfV_oneitem(
            alpha_, delta1_, delta2_, gamma)

    return ans
