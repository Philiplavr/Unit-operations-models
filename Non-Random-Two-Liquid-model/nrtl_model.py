import numpy as np

# Antoine parameters (για P* σε Pascal, T σε Kelvin) 
#  P*(T) = exp(A + B/T + C*ln(T) + D*T^E)
ANTOINE = {
    #          A         B        C         D         E
    "MeOH": [82.718,  -6904.5,  -8.8622,  7.4664e-6,  2],
    "Ac":   [57.9467, -5355.27, -5.21058,  1.24493e-14, 5],
}


NRTL_PARAMS = {
    # (i,j): [A, B, C, D, E, F]
    (0, 1): [0,  114.147, 0.3, 0, 0, 0],
    (1, 0): [0,  101.885, 0.3, 0, 0, 0],   
}


def _tau(i, j, T):
    """τ_ij(T)"""
    A, B, C, D, E, F = NRTL_PARAMS[(i, j)]
    return A + B / T + E * np.log(T) + F * T


def _alpha(i, j, T):
    """α_ij(T)"""
    _, _, C, D, _, _ = NRTL_PARAMS[(i, j)]
    return C + D * (T - 273.15)


def _G(i, j, T):
    return np.exp(-_alpha(i, j, T) * _tau(i, j, T))


def ln_gamma(x, T):
    x = np.array(x, dtype=float)
    N = 2

    tau = np.array([[0 if i == j else _tau(i, j, T) for j in range(N)] for i in range(N)])
    G   = np.array([[1 if i == j else _G(i, j, T)   for j in range(N)] for i in range(N)])

    ln_g = np.zeros(N)
    for i in range(N):
        # Term 1
        term1 = np.sum(x * tau[:, i] * G[:, i]) / np.sum(x * G[:, i])

        # Term 2
        term2 = 0.0
        for j in range(N):
            denom_j = np.sum(x * G[:, j])
            weighted_tau_j = np.sum(x * tau[:, j] * G[:, j]) / denom_j
            term2 += x[j] * G[i, j] / denom_j * (tau[i, j] - weighted_tau_j)

        ln_g[i] = term1 + term2
    return ln_g


def gamma(x, T):
    """Επιστρέφει γ_i = exp(ln_γ_i)."""
    return np.exp(ln_gamma(x, T))


# Τάση ατμών (Antoine) 
def P_sat(comp, T):
    A, B, C, D, E = ANTOINE[comp]
    return np.exp(A + B / T + C * np.log(T) + D * T**E)


def K_NRTL(x, T, P):
    g = gamma(x, T)
    Ps = np.array([P_sat("MeOH", T), P_sat("Ac", T)])
    return g * Ps / P


def K_ideal(T, P):
    """Κ_i = P*_i / P  (ιδανικό υγρό, γ_i = 1)"""
    Ps = np.array([P_sat("MeOH", T), P_sat("Ac", T)])
    return Ps / P
