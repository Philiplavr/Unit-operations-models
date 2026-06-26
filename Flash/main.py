import numpy as np
import pandas as pd

from thermo_models import Wilson_K,SRK
from solvers import solve_rachford_rice,iterative_flash

T = 40 + 273.15 # K
P = 2 # BAR

# Load dataset  
data = pd.read_csv("data/components.csv")
data.set_index("Compound", inplace=True)


# Ερώτημα α)
print(f"\n{'='*60}")
print("-> ΕΡΩΤΗΜΑΤΑ (α): K όλων των συστατικών για Τ=40°C και P=2bar:")
print(f"{'='*60}")
print(Wilson_K(T,P,data["Tc_K"],data["Pc_bar"],data["omega"]))

# Dictionary για να κάνω αντιστοίχηση με το Dataframe  μου
cases = [
    {
        "name": "Case 1",
        "T_C": 80, "P": 2,
        "composition": {"n-C4H10": 0.25, "n-C5H12": 0.25, "nC6": 0.25, "nC7": 0.25}
    },
    {
        "name": "Case",
        "T_C": -80, "P": 40,
        "composition": {"CH4": 0.8, "nC10": 0.2}
    },
    {
        "name": "Case 3",
        "T_C": -100, "P": 159,
        "composition": {"H2": 0.1, "CH4": 0.5, "C3H8": 0.1, "n-C5H12": 0.1, "nC6": 0.1, "nC10": 0.1}
    },
]

for case in cases:
    
    T_K = case["T_C"]  + 273.15 # K
    P = case["P"]
    compounds = list(case["composition"].keys())
    z = np.array(list(case["composition"].values()))
    
    sub_data = data.loc[compounds]
    
    #Αρχικοποίηση object SRK
    srk_model = SRK(
        Tc=sub_data["Tc_K"].values, 
        Pc=sub_data["Pc_bar"].values, 
        omega=sub_data["omega"].values
    )

    # Ερώτημα (b)
    K_wilson = Wilson_K(T_K,P,sub_data["Tc_K"],sub_data["Pc_bar"],sub_data["omega"])
    VF_wilson = solve_rachford_rice(z,K_wilson.values)

    # Ερώτημα (c): Fugacity coefitients 
    phi_vapor = srk_model.get_fugacity_coeffs(T_K, P, z, phase='Vapor')
    phi_liquid = srk_model.get_fugacity_coeffs(T_K, P, z, phase='Liquid')

    # Ερώτημα (d)
    VF_flash,x_flash,y_flash,K_flash = iterative_flash(T_K, P, K_wilson.values, z, srk_model)

    

    print(f"\n{'='*60}")
    print(f" ΣΥΣΤΗΜΑ: {case['name']} | T = {case['T_C']} °C, P = {P} bar")
    print(f"{'='*60}")
    
    print("\n-> ΕΡΩΤΗΜΑΤΑ (β): Αρχική Εκτίμηση (Wilson & Rachford-Rice)")
    print(f"  Αρχικό V/F (Wilson): {VF_wilson:.4f}")
    
    print("\n-> ΕΡΩΤΗΜΑ (γ): Συντελεστές τάσης διαφυγής SRK (Θεωρώντας το z ως 100% Υγρό ή 100% Ατμό)")
    df_gamma = pd.DataFrame({
        "Συστατικό": compounds,
        "z (Feed)": z,
        "φ_Liquid (SRK)": np.round(phi_liquid, 4),
        "φ_Vapor (SRK)": np.round(phi_vapor, 4)
    })
    print(df_gamma.to_string(index=False))
    
    print("\n-> ΕΡΩΤΗΜΑ (δ): Τελικά Αποτελέσματα Επαναληπτικού Flash (SRK)")
    
    # Έλεγχος αν το μίγμα είναι όντως διφασικό
    if VF_flash < 0:
        print("  Το τελικό V/F είναι < 0. Το μίγμα είναι υπόψυκτο υγρό (100% Υγρό).")
    elif VF_flash > 1:
        print("  Το τελικό V/F είναι > 1. Το μίγμα είναι υπέρθερμος ατμός (100% Ατμός).")
    else:
        print(f"  Τελικό V/F (Κλάσμα Ατμού): {VF_flash:.4f}")
        print(f"  Τελικό L/F (Κλάσμα Υγρού): {(1 - VF_flash):.4f}\n")
        
        df_delta = pd.DataFrame({
            "Συστατικό": compounds,
            "z (Feed)": z,
            "x (Liquid)": np.round(x_flash, 4),
            "y (Vapor)": np.round(y_flash, 4),
            "K_final (SRK)": np.round(K_flash, 4)
        })
        print(df_delta.to_string(index=False))
        
    print(f"{'-'*60}\n")





# Ερώτημα (e) χωρις τις ανακυκλώσεις

print(f"\n{'='*60}")
print("-> ΕΡΩΤΗΜΑΤΑ (e):")
print(f"{'='*60}")

stages = [
    {"T": 95, "P": 100}, # μοναδα 1
    {"T": 70, "P": 90}, # μοναδα 2 κλπ
    {"T": 50, "P": 90},
    {"T": -40, "P": 80},
    {"T": -20, "P": 10}   
]

z = np.array([0.75, 0.1, 0.1, 0.05])
comp_list = ["CH4","C2H6","n-C5H12","nC10"]
df = data.loc[comp_list]
srk = SRK(df["Tc_K"],df["Pc_bar"],df["omega"])

j = 0
for i in stages:
    print(f'\n Flash στη μονάδα U-10{j}')
    T_K = i["T"] + 273.15
    P = i["P"]


    K_init = Wilson_K(T_K,P,df["Tc_K"],df["Pc_bar"],df["omega"])
    
    VF,x,y,K = iterative_flash(T_K, P, K_init.values, z, srk)


    if VF >= 1.0:
        VF = 1.0
        y = z.copy()  # Όλη η τροφοδοσία φεύγει ως αέριο
        x = np.zeros_like(z) # Μηδενικό υγρό
    elif VF <= 0.0:
        VF = 0.0
       
  
    res_df = pd.DataFrame({
        "Component": comp_list,
        "Feed_z": np.round(z, 4),
        "Liquid_x": np.round(x, 4),
        "Vapor_y": np.round(y, 4)
    })
    print(res_df.to_string(index=False))
    print(f"--- Ανάκτηση Ατμού (V/F) στη U-10{j}: {VF:.4f} ---")

    z = y # το αέριο (y) συνεχίζει στην επόμενη μονάδα
    j = j+1
    
