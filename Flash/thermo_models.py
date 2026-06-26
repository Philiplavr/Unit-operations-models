import numpy as np

def Wilson_K (T, P, Tc, Pc, omega):
    """
    Υπολογισμός συντελεστή κατανομής Κ
    από την εξίσωση Wilson
    """

    return (Pc/P)*np.exp(5.37*(1 + omega)*(1-Tc/T))

class SRK:
    def __init__(self,Tc, Pc, omega):
        # ΜΑΤΑΤΡΟΠΗ ΤΟΥ PANDAS DATAFRAME ΣΕ NUMPY ARRAY ΓΙΑ ΕΥΚΟΛΕΣ ΠΡΆΞΕΙΣ
        self.Tc = np.array(Tc, dtype=float)
        self.Pc = np.array(Pc, dtype=float)
        self.omega = np.array(omega, dtype=float)

        # Prosoxh se monades douleuw se K kai bar
        self.R = 83.1446 # (bar cm^3)/(mol K) 

    def calc_parameters(self,T,P,composition):
        z = np.array(composition, dtype=float)

        bi = 0.08664*(self.R * self.Tc)/self.Pc
        b = np.sum(z*bi)

        mi = 0.480 + 1.574*self.omega - 0.176*(self.omega)**2

        ai = (0.42748*( (self.R*self.Tc)**2 )/self.Pc )* (1 + mi*(1 - np.sqrt(T/self.Tc) ) )**2
        
        #vectoriation instead of a for loop because NUmpy does the operrations in C 'under the hood'
        ai_2d = ai[:, np.newaxis]
        aj_2d = ai[np.newaxis, :]
        aij = np.sqrt(ai_2d * aj_2d) # thewrw kij = 0

        zi_2d = z[:, np.newaxis]
        zj_2d = z[np.newaxis, :]
        a = np.sum(zi_2d * zj_2d * aij)

        A = (a * P) / (self.R * T)**2
        B = (b * P) / (self.R * T)
       
        Aij = (aij * P) / (self.R * T)**2
        Bi = (bi * P) / (self.R * T)
        
        # Αποθηκεύουμε για υπολογισμό του ln(φi)
        self.A = A
        self.B = B
        self.Aij = Aij
        self.Bi = Bi
        
        return A, B

    def get_Z(self,T,P,composition,phase):
        A, B = self.calc_parameters(T, P, composition)
        
        # Z^3 - Z^2 + (A - B - B^2)Z - AB = 0
        c0 = -1.0
        c1 = A - B - B**2
        c2 = -A * B
        
        roots = np.roots([1.0, c0, c1, c2])
        real_roots = roots[np.isreal(roots)].real
        
        
        if phase.lower() in ['vapor', 'v']:
            return np.max(real_roots)
        elif phase.lower() in ['liquid','l']:
            return np.min(real_roots)
        else:
            raise ValueError("Phase must be 'Vapor' or 'Liquid'")
        
    def get_fugacity_coeffs(self, T, P, composition, phase):
            Z = self.get_Z(T, P, composition, phase)
            x = np.array(composition, dtype=float)
            
            # Υπολογισμός του αθροίσματος Σ(xj * Aij)
            # Στο NumPy το άθροισμα αυτό αντιστοιχεί σε γινόμενο πίνακα (Aij) με διάνυσμα (x)
            sum_j_xj_Aij = np.dot(self.Aij, x)
            
            term1 = (self.Bi / self.B) * (Z - 1)
            term2 = np.log(Z - self.B)
            
            # mμεγάλη αγκύλη
            agkyli = (2 * sum_j_xj_Aij / self.A) - (self.Bi / self.B)
            
            term3 = (self.A / self.B) * agkyli * np.log(1 + self.B / Z)
            
            ln_phi = term1 - term2 - term3
            phi = np.exp(ln_phi)
            
            return phi

