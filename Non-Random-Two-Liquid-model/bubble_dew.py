import numpy as np
# from scipy.optimize import brentq
from nrtl_model import K_NRTL, K_ideal


def _dK_dT(x, T, P, dT=0.1, ideal=False):
    """Αριθμητική παράγωγος dK/dT (κεντρικές διαφορές)."""
    if ideal:
        Kp = K_ideal(T + dT, P)
        Km = K_ideal(T - dT, P)
    else:
        Kp = K_NRTL(x, T + dT, P)
        Km = K_NRTL(x, T - dT, P)
    return (Kp - Km) / (2 * dT)


def bubble_T(z, P, T_init=None, ideal=False, tol=1e-6, max_iter=100):

    z = np.array(z, dtype=float)


    if T_init is None:
        T_init = 330.0   # K αρχική εκτίμηση

    T = float(T_init)

    for it in range(max_iter):
        K = K_ideal(T, P) if ideal else K_NRTL(z, T, P)

        f  = np.sum(z * K) - 1.0
        df = np.sum(z * _dK_dT(z, T, P, ideal=ideal))
        T_new = T - f / df # Newton Raphson 

        if abs(T_new - T) < tol:
            T = T_new
            K = K_ideal(T, P) if ideal else K_NRTL(z, T, P)
            break
        T = T_new

    return T, z * K / (z * K).sum()   # επιστρέφει T και y


def dew_T(z, P, T_init=None, ideal=False, tol=1e-6, max_iter=100):
   
    z = np.array(z, dtype=float)

    if T_init is None:
        T_init = 330.0

    T = float(T_init)
    x = z / z.sum()  # αρχική εκτίμηση υγρής σύστασης

    for it in range(max_iter):
        K = K_ideal(T, P) if ideal else K_NRTL(x, T, P)

        x = z / K
        x /= x.sum()
        f  = np.sum(z / K) - 1.0
        df = -np.sum(z / K**2 * _dK_dT(x, T, P, ideal=ideal))
        T_new = T - f / df # Newton Raphson 

        if abs(T_new - T) < tol:
            T = T_new
            K = K_ideal(T, P) if ideal else K_NRTL(x, T, P)
            break
        T = T_new

    x = z / K
    x /= x.sum() # κανονικοποίηση
    return T, x
