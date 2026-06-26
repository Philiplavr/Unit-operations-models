import numpy as np
from scipy.optimize import fsolve
from thermo_models import Wilson_K


def RR_objective(VF, z, K):
    return np.sum(z * (K - 1) / (1 + VF * (K - 1)))

def solve_rachford_rice(z, K):
    Bubble_point = np.sum(K*z)
    Dew_point = np.sum(z/K)

    if Bubble_point <=1:
        return 0.0 # 100% υγρο
    elif Dew_point <= 1: 
        return 1.0 # 100% αέριο
    
    root = fsolve(RR_objective, x0=0.5, args = (z,K))

    # Περιορισμός της λύσης στο [0, 1]
    return np.clip(root[0],0.0,1.0)

def iterative_flash(T, P, K_initial, z, srk_model, tol=1e-3, max_iter=400):
    """
    Επαναληπτικός υπολογισμό διαχωρισμού Flash.
    Επιστρέφει το V/F, x (υγρό), y (ατμός) και τα τελικά K.
    """
    K_old = np.array(K_initial, dtype=float)
    z = np.array(z, dtype=float)
    
    for iteration in range(max_iter):
        # Επίλυση Rachford-Rice για το V/F με τα τρέχοντα K
        VF = solve_rachford_rice(z, K_old)
        
        # Υπολογισμός των συστάσεων x και y
        x = z / (1.0 + VF * (K_old - 1.0))
        y = K_old * x
        

        phi_liquid = srk_model.get_fugacity_coeffs(T, P, x, phase='Liquid')
        phi_vapor = srk_model.get_fugacity_coeffs(T, P, y, phase='Vapor')
        

        K_new = phi_liquid / phi_vapor
        
        #  σύγκλισης κατά Cauchy
        error = np.max(np.abs((K_new - K_old) / K_old))
        
        if error < tol:
            print(f"Επιτυχής σύγκλιση σε {iteration + 1} επαναλήψεις. Σφάλμα: {error:.2e}")
            return VF, x, y, K_new
        
        K_old = K_new
        
    print(f"Δεν επετεύχθη σύγκλιση μετά από {max_iter} επαναλήψεις.")
    return VF, x, y, K_new

