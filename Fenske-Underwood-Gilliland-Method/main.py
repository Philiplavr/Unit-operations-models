import json
import numpy as np
from scipy.optimize import brentq
from thermo_models import SRK

def load_data(filepath="debutanizer_data.json"):
    with open(filepath) as f:
        return json.load(f)



#  Mass Balance
# (B, xB) = f(F, zF, D, xD)
def mass_balance(F, zF, D, xD):
    
    zF = np.array(zF, dtype=float)
    xD = np.array(xD, dtype=float)

    B = F - D                                  # TMB
    xB = (F * zF - D * xD) / B                # CMB

    # sanity checks
    assert abs(zF.sum() - 1.0) < 1e-6, "zF must sum to 1"
    assert abs(xD.sum() - 1.0) < 1e-6, "xD must sum to 1"
    assert B > 0, "Bottoms flow is negative – check D"
    assert np.all(xB >= -1e-9), "Negative mole fraction in bottoms"

    xB = np.clip(xB, 0, None)   # remove Negatives
    return B, xB

def HK_LH(xD,xB):
    # ! Τα components είναι ταξινομημένα από ελαφρύτερο → βαρύτερο (αυξανόμενο boiling point)
    xD = np.array(xD, dtype=float)
    xB = np.array(xB,dtype=float)

   
    
    tol = 1e-4
    in_both = np.where((xD > tol) & (xB > tol))[0]

    # HK: lightest component predominantly in bottoms (xB > xD)
    hk_candidates = in_both[xB[in_both] > xD[in_both]]
    HKidx = hk_candidates[0]

    # LK: heaviest component predominantly in distillate (xD > xB)
    lk_candidates = in_both[xD[in_both] > xB[in_both]]
    LKidx = lk_candidates[-1]

    return LKidx, HKidx


def relative_volatility(T_list, P_list, x_list, srk_model, HKidx):
    """
    T_list = [T_feed, T_distillate, T_bottoms]  (K)
    P_list = [P_feed, P_distillate, P_bottoms]  (bar)
    x_list = [zF, xD, xB]  (compositions)
    """
    alpha_all = []

    for T, P, x in zip(T_list, P_list, x_list):
        x = np.array(x, dtype=float)

        phi_L = srk_model.get_fugacity_coeffs(T, P, x, 'liquid')
        phi_V = srk_model.get_fugacity_coeffs(T, P, x, 'vapor')

        K = phi_L / phi_V          # Ki = φiL / φiV

        alpha = K / K[HKidx]       # αi = Ki / K_HK

        alpha_all.append(alpha)

    # Geometric mean across the 3 conditions
    alpha_mean = (alpha_all[0] *alpha_all[1]*alpha_all[2]) ** (1/3)



    return alpha_mean

#  derive D and xD from specifications
def specs_to_distillate(data):
    """
    Convert JSON to D [kmol/h] and xD.
    """

    F      = data["operating_conditions"]["F_kmol_per_h"]
    comps  = data["feed"]["components"]
    zF_pct = data["feed"]["zF_mol_pct"]
    zF     = np.array(zF_pct) / 100.0

    specs_D = data["specifications"]["distillate"]
    specs_B = data["specifications"]["bottoms"]

    D_flows = np.zeros(len(comps))

    for i, comp in enumerate(comps):
        Fi = F * zF[i]                         # molar flow of component i in feed

        if comp in specs_D:
            rec = specs_D[comp]["value"]
            D_flows[i] = rec * Fi

        elif comp in specs_B:
            rec_B = specs_B[comp]["value"]
            D_flows[i] = (1.0 - rec_B) * Fi #TMB

      
    D  = D_flows.sum()
    xD = D_flows / D

    return F, zF, D, xD, comps

# Fenske (Nmin at total reflux)
def fenske(xD, xB, alpha, HKidx, LKidx):
    return np.log( (xD[LKidx]/xB[LKidx]) * (xB[HKidx]/xD[HKidx]) ) / np.log(alpha[LKidx])


# Underwood (Rmin at min reflux)
def underwood(zF, xD, alpha, HKidx, q):
 
    zF    = np.array(zF,    dtype=float)
    xD    = np.array(xD,    dtype=float)
    alpha = np.array(alpha, dtype=float)

    def f(theta):
        return np.sum(alpha * zF / (alpha - theta)) - (1.0 - q)

    # Sort components by volatility descending to find bracket around HK
    sorted_idx = np.argsort(alpha)[::-1]          #  sort High to low [::-1] reverces the list
    hk_pos     = np.where(sorted_idx == HKidx)[0][0]

    # theta must be between alpha_HK (=1) and alpha_LK (next lighter)
    alpha_lo = alpha[HKidx]                        # = 1.0
    alpha_hi = alpha[sorted_idx[hk_pos - 1]]       # LK volatility

    eps   = 1e-8
    theta = brentq(f, alpha_lo + eps, alpha_hi - eps) # brentq  bisection-based root finder

    Rmin = np.sum(alpha * xD / (alpha - theta)) - 1.0

    return theta, Rmin



def Y_X(X):
    return 1.0 - np.exp(1.49 + 0.315*X - 1.805*X**(-0.1))


def gilliland(Nmin, Rmin, R):
    X = (R - Rmin) / (R + 1.0)
    Y = Y_X(X)
    return (Nmin + Y) / (1.0 - Y) # return N


def gilliland_R(Nmin, Rmin, N):
    Y_target = (N - Nmin) / (N + 1.0)

    # X must be in (0, 1). f is monotone so brentq works directly
    X = brentq(lambda X: Y_X(X) - Y_target, 1e-6, 1.0 - 1e-6)

    return (Rmin + X) / (1.0 - X) # return R


# Kirkbride / optimal feed stage
def kirkbride(N, B, D, zF, xD, xB, LKidx, HKidx):
   
    ratio = 10 ** (0.206 * np.log10((B / D) * (zF[HKidx] / zF[LKidx]) * (xB[LKidx] / xD[HKidx]) ** 2))
    # NR/NS = ratio  and  NR + NS = N
    NR = N * ratio / (1.0 + ratio)
    NS = N / (1.0 + ratio)
    Nf = round(NR)          # feed stage counted from top

    return NR, NS, Nf


if __name__ == "__main__":
    data = load_data("debutanizer_data.json")

    # a)  Mass Balance 
    F, zF, D, xD, comps = specs_to_distillate(data)
    B, xB = mass_balance(F, zF, D, xD)


    # BLA BLA gia print --
    print("MASS BALANCE RESULTS")

    print(f"Feed     F  = {F:.2f} kmol/h")
    print(f"Distil.  D  = {D:.2f} kmol/h")
    print(f"Bottoms  B  = {B:.2f} kmol/h")
    print()
    print(f"{'Comp':<6} {'zF':>8} {'xD':>8} {'xB':>8}")
    print("-" * 35)

    for i, comp in enumerate(comps):
        print(f"{comp:<6} {zF[i]:>8.4f} {xD[i]:>8.4f} {xB[i]:>8.4f}")

    print(f"{'SUM':<6} {zF.sum():>8.4f} {xD.sum():>8.4f} {xB.sum():>8.4f}")


    lk,hk = HK_LH(xB=xB,xD=xD)
    print()
    print(f'Heavy key at index {hk}, xD = {xD[hk]} and Light key at index {lk}, xB = {xB[lk]} \n')
    


    # c) Relative volatilities via SRK
    # Components: iC4, nC4, iC5, nC5, nC6, nC7, nC8, nC9
    Tc    = np.array([408.14, 425.15, 460.43, 469.65, 507.43, 540.26, 568.83, 595.65])
    Pc    = np.array([ 36.48,  37.969, 33.812, 33.688,  30.123, 27.358, 24.862, 23.056])
    omega = np.array([0.17702, 0.201, 0.22748, 0.24862, 0.30463, 0.35109, 0.39625, 0.43771])

    # Simulator results: convert mmHg→bar and °C→K
    mmHg_to_bar = 0.00133322
    P_list = np.array([1569.918, 1495.1635, 1644.676]) * mmHg_to_bar  # feed, top, bot [bar]
    T_list = np.array([  50.7559,    49.0,    52.4342]) + 273.15       # feed, top, bot [K]
    x_list = [zF, xD, xB]

    LKidx, HKidx = HK_LH(xD=xD, xB=xB)

    srk = SRK(Tc, Pc, omega)
    alpha_mean = relative_volatility(T_list, P_list, x_list, srk, HKidx)

    print("RELATIVE VOLATILITIES (with respect to HK)")
    feed_comps = ["iC4", "nC4", "iC5", "nC5", "nC6", "nC7", "nC8", "nC9"]
    for i, comp in enumerate(feed_comps):
        print(f"  {comp:<6}  α = {alpha_mean[i]:.4f}")

    # d) Nmin από την εξίσωση Fenske
    N_min = fenske(xD,xB,alpha_mean,HKidx,LKidx)
    print(f'{round(N_min)}')

    # e) Rmin from Underwood
    q = 1.0  # saturated liquid feed
    theta, Rmin = underwood(zF, xD, alpha_mean, HKidx, q)
    print(f"\nUnderwood θ  = {theta:.4f}")
    print(f"Rmin         = {Rmin:.4f}")

    # f) Gilliland
    R = 1.5 * Rmin                   
    N = gilliland(N_min, Rmin, R)
    R_back = gilliland_R(N_min, Rmin, round(N))

    print(f"\nGilliland (R = 1.5·Rmin = {R:.4f})")
    print(f"  N            = {N:.2f}  →  {round(N)} stages")
    print(f"  R back-calc  = {R_back:.4f}  (from N={round(N)})")

    # g) Kirkbride – optimal feed stage
    NR, NS, Nf = kirkbride(round(N), B, D, zF, xD, xB, LKidx, HKidx)
    print(f"\nKirkbride feed stage location")
    print(f"  NR (rectifying) = {NR:.2f}")
    print(f"  NS (stripping)  = {NS:.2f}")
    print(f"  Feed stage Nf   = {Nf}  (from top)")
