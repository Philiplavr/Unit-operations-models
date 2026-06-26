import numpy as np
import matplotlib.pyplot as plt

from nrtl_model import K_NRTL, K_ideal, gamma, P_sat
from bubble_dew import bubble_T, dew_T


#  ΔΕΔΟΜΕΝΑ ΣΥΣΤΗΜΑΤΟΣ

# Πρώτη αποστακτική στήλη 
xD1_MeOH = 0.35    
xB1_MeOH = 0.995    
zF1_MeOH = 0.53    
RR1      = 3.0      # λόγος αναρροής
q1       = 1.0      # κορεσμένο υγρό

# Δεύτερη στήλη (10 bar)
xD2_MeOH = 0.60
xB2_MeOH = 0.005
zF2_MeOH = 0.35    # ≈ αζεότροπο στα 10 bar



def check_gamma():
    x_test = [0.5, 0.5]
    T_test = 330.0  # K
    g = gamma(x_test, T_test)
    print(f"γ_MeOH = {g[0]:.4f},  γ_Ac = {g[1]:.4f}  (σε T={T_test} K, x={x_test})")



#  (b) Συντελεστές τάσης διαφυγής υγρής φάσης
#      φi^L = γi * P*i / P   
def calc_fugacity_coeffs(x, T, P):
    """
    φi^L = γi * Pi* / P
    φi^V ≈ 1  (ιδανικό αέριο)
    """
    g = gamma(x, T)
    Ps = np.array([P_sat("MeOH", T), P_sat("Ac", T)])
    phi_L = g * Ps / P
    phi_V = np.ones(2) # ιδανικό αέριο/ παραδοχή

    print(f"  φ_MeOH^L = {phi_L[0]:.4f},  φ_Ac^L = {phi_L[1]:.4f}")
    print(f"  φ_MeOH^V = {phi_V[0]:.4f},  φ_Ac^V = {phi_V[1]:.4f}  (ιδανικό αέριο)")
    return phi_L, phi_V


#  (g) Txy διαγράμματα  (P = 0.1, 1, 10 bar)
#      NRTL  vs  Ιδανικό υγρό
def Txy_diagram(P_bar, n_points=100, ideal=False):
    
    P = P_bar * 1e5   # Pa
    x_range = np.linspace(0, 1, n_points)

    T_bub = np.zeros(n_points)
    T_dew = np.zeros(n_points)

    T_prev_bub = None
    T_prev_dew = None
    for i, x_i in enumerate(x_range):
        z_bub = [x_i, 1 - x_i]
        z_dew = [x_i, 1 - x_i]

        T_bub[i], _ = bubble_T(z_bub, P, T_init=T_prev_bub, ideal=ideal)
        T_dew[i], _ = dew_T(z_dew, P, T_init=T_prev_dew, ideal=ideal)
        T_prev_bub = T_bub[i]
        T_prev_dew = T_dew[i]

    return x_range, T_bub, T_dew


def plot_Txy():
    pressures = [0.1, 1.0, 10.0]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=False)

    for ax, P in zip(axes, pressures):
        # NRTL
        x, Tb_nrtl, Td_nrtl = Txy_diagram(P, ideal=False)
        # Ιδανικό
        x, Tb_ideal, Td_ideal = Txy_diagram(P, ideal=True)

        ax.plot(x, Tb_nrtl  - 273.15, 'b-',  label='Bubble (NRTL)')
        ax.plot(x, Td_nrtl  - 273.15, 'b--', label='Dew (NRTL)')
        ax.plot(x, Tb_ideal - 273.15, 'r-',  label='Bubble (Ιδανικό)', alpha=0.6)
        ax.plot(x, Td_ideal - 273.15, 'r--', label='Dew (Ιδανικό)',   alpha=0.6)

        ax.set_xlabel('x, y  MeOH')
        ax.set_ylabel('T [°C]')
        ax.set_title(f'Txy  —  P = {P} bar')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('Txy_diagrams.png', dpi=150)
    plt.show()
    print("-> Αποθηκεύτηκε: Txy_diagrams.png")



#  (d) Σημείο φυσαλίδας τροφοδοσίας 
def feed_bubble_point():
    P = 1.0 * 1e5   # Pa
    z = [zF1_MeOH, 1 - zF1_MeOH]

    T_bub, y_bub = bubble_T(z, P)
    print(f"T_bub τροφοδοσίας = {T_bub - 273.15:.2f} °C")
    print(f"y_bub = [MeOH={y_bub[0]:.4f}, Ac={y_bub[1]:.4f}]")

#  (f) Σημείο δρόσου τροφοδοσίας 
def feed_dew_point():
    P = 1.0 * 1e5   # Pa
    z = [zF1_MeOH, 1 - zF1_MeOH]

    T_dew, y_dew = dew_T(z, P)
    print(f"T_dew τροφοδοσίας = {T_dew - 273.15:.2f} °C")
    print(f"x_dew = [MeOH={y_dew[0]:.4f}, Ac={y_dew[1]:.4f}]")


#  (h) x-y διάγραμμα (P=1 bar) + McCabe-Thiele 1ης στήλης
def xy_from_Txy(P_bar, n_points=200):
    P = P_bar * 1e5
    x_range = np.linspace(0.001, 0.999, n_points)
    y_range = np.zeros(n_points)

    T_prev = None
    for i, x_i in enumerate(x_range):
        z = [1 - x_i, x_i]
        T, _ = bubble_T(z, P, T_init=T_prev)
        K = K_NRTL(z, T, P)
        y_range[i] = K[1] * x_i   # y_Ac
        T_prev = T

    return x_range, y_range


def operating_lines(xD, xB, zF, RR, q):
    x_plot = np.linspace(0, 1, 500)

    # ROL
    y_ROL = (RR / (RR + 1)) * x_plot + xD / (RR + 1)

    # q-line (q=1: κατακόρυφη στο zF)
    if q == 1.0:
        x_q = np.array([zF, zF])
        y_q = np.array([0, 1])
    else:
        y_q = (-q / (1 - q)) * x_plot + zF / (1 - q)
        x_q = x_plot

    # Τομή ROL με q-line 
    if q == 1.0:
        # q-line κατακόρυφη στο x=zF: βάζουμε x=zF στην ROL
        x_int = zF
        y_int = (RR / (RR + 1)) * zF + xD / (RR + 1)
    else:
        m1, b1 = RR / (RR + 1), xD / (RR + 1)
        m2, b2 = -q / (1 - q), zF / (1 - q)
        x_int = (b2 - b1) / (m1 - m2)
        y_int = m1 * x_int + b1

    return {
        "ROL":   (x_plot, y_ROL),
        "q":     (x_q, y_q),
        "SOL":   ([x_int, xB], [y_int, xB]),
        "x_int": x_int,
        "y_int": y_int,
    }


def plot_McCabe_Thiele():
    """
    Ερώτημα (h): x-y + McCabe-Thiele για την 1η στήλη (P=1 bar).
    """
    P_bar = 1.0
    x_vle, y_vle = xy_from_Txy(P_bar)

    lines = operating_lines(
        xD = 1 - xD1_MeOH,   # xD σε ακετόνη 
        xB = 1 - xB1_MeOH,
        zF = 1 - zF1_MeOH,
        RR = RR1,
        q  = q1
    )

    fig, ax = plt.subplots(figsize=(7, 7))

    # Καμπύλη ισορροπίας
    ax.plot(x_vle, y_vle, 'b-', label='VLE (NRTL)')
    ax.plot([0, 1], [0, 1], 'k--', lw=0.8, label='y=x')

    # Γραμμές λειτουργίας
    ax.plot(*lines["ROL"], 'g-', label='ROL')
    ax.plot(*lines["q"],   'orange', label='q-line')
    ax.plot(*lines["SOL"], 'r-', label='SOL')

    # Σκαλοπάτια McCabe-Thiele
    xD_val = lines["x_int"] * 0 + (1 - xD1_MeOH)   # = 1 - xD1_MeOH (ακετόνη)
    xB_val = 1 - xB1_MeOH
    x_int_val = lines["x_int"]
    y_int_val = lines["y_int"]

    # SOL κλίση: από (x_int, y_int) 
    sol_slope = (y_int_val - xB_val) / (x_int_val - xB_val) if x_int_val != xB_val else 1.0

    def op_line(x):
        if x >= x_int_val:
            return (RR1 / (RR1 + 1)) * x + (1 - xD1_MeOH) / (RR1 + 1)
        else:
            return xB_val + sol_slope * (x - xB_val)

    vle_inv = lambda y: float(np.interp(y, y_vle, x_vle))

    step_x, step_y = [1 - xD1_MeOH], [1 - xD1_MeOH]
    x_cur = 1 - xD1_MeOH
    y_cur = 1 - xD1_MeOH
    n_stages = 0
    for _ in range(50):
        x_eq = vle_inv(y_cur)           # οριζόντιο: y σταθερό => VLE
        step_x += [x_eq];  step_y += [y_cur]
        y_new = op_line(x_eq)           # κατακόρυφο: x σταθερό => γραμμή λειτουργίας
        step_x += [x_eq];  step_y += [y_new]
        n_stages += 1
        x_cur, y_cur = x_eq, y_new
        if x_cur <= xB_val + 1e-4:
            break

    ax.plot(step_x, step_y, 'purple', lw=1.2, label=f'Βαθμίδες ({n_stages})')
    ax.annotate(f'N={n_stages}', xy=(0.05, 0.9), xycoords='axes fraction', color='purple')

    ax.set_xlabel('x_Ac  (μοριακό κλάσμα ακετόνης)')
    ax.set_ylabel('y_Ac  (μοριακό κλάσμα ακετόνης)')
    ax.set_title('McCabe-Thiele — 1η Στήλη (P=1 bar, NRTL)')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('McCabe_Thiele.png', dpi=150)
    plt.show()
    print("-> Αποθηκεύτηκε: McCabe_Thiele.png")



if __name__ == "__main__":

    # (a) Επαλήθευση γ
    print("\n(a) Έλεγχος συντελεστών ενεργότητας:")
    check_gamma()

    # (b/c) Συντελεστές τάσης διαφυγής
    print("\n(b) Συντελεστές τάσης διαφυγής (φ_i^L):")
    calc_fugacity_coeffs(x=[0.5, 0.5], T=330.0, P=1e5)

    # (d) Σημείο φυσαλίδας τροφοδοσίας
    print("\n(e/f) Σημείο φυσαλίδας τροφοδοσίας:")
    feed_bubble_point()

     # (f) Σημείο δρόσου τροφοδοσίας
    print("\n(e/f) Σημείο δρόσου τροφοδοσίας:")
    feed_dew_point()

    # (g) Txy διαγράμματα
    print("\n(g) Σχεδίαση Txy διαγραμμάτων...")
    plot_Txy()

    # (h) McCabe-Thiele
    print("\n(h) Σχεδίαση McCabe-Thiele...")
    plot_McCabe_Thiele()

    print("\nΟλοκλήρωση.")
