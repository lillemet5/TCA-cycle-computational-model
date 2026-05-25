from mpl_toolkits.mplot3d import Axes3D
from dataclasses import dataclass
import numpy as np
from scipy import constants 
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from scipy.optimize import fsolve

R=(constants.Avogadro*constants.Boltzmann)/1000 # converted to kJ/(Mol K)
T=273+28   #28degreee celsius.   K301.15
l=0.17
pH=7.2
# pH = 7
Hplus = 10**(-pH)       # Used for thermodynamic binding polynomials

vmaxes={"PDH":{"vmax":0.122} # Mol * sec^-1 * (L mito)^-1
    ,"CIT_SYN":{"vmax":11.6} 
    ,"ACON":{"vmax":32.1e-3}
    ,"ICIT":{"vmax":425e-3}
    ,"aKGD":{"vmax":77.0e-3}
    ,"SUCCoA":{"vmax":0.582}
    ,"SUCD":{"vmax":62.3e-3}
    ,"FUM":{"vmax":7.12e-3}
    ,"MAL":{"vmax":6.940}
    ,"NDP":{"vmax":26.5e-3}
    ,"ASPAMIN":{"vmax":7.960}
    }
gibbs_energy_db= {#from Cambridge Chemical Biophysics T=298.25, l= 0.17 M
    "ATP": -2771,
    "ADP": -1903.96,
    "PI": -1098.27,
    "GTP": -2771,
    "GDP": -1903.96,
    "ACCOA": -178.19,
    "COAS": -0.72,
    "OAA": -794.41,
    "CIT": -1165.59,
    "ICIT": -1158.94,
    "NAD": 18.10,
    "NADH": 39.31,
    "aKG": -793.41,
    "CO3": -530.71,
    "SCOA": -507.55,
    "SUC":-690.44,
    "FUM": -603.32,
    "MAL":-842.66,
    "CoQ": 65.17,
    "CoQH2":-23.3,
    "ASP":-692.26,
    "GLU":-692.4,
    "H2O":-235.74,
    "PYR": -470.82
}

def safe_divide(den, eps=1e-12):
    return np.maximum(den, eps)


def K0_from_deltaG_kJ(deltaG_kJ_mol):
    """Alberty ΔfG° database is kJ mol⁻¹; R*T is converted to kJ mol⁻¹ K⁻¹."""
    return np.exp(-deltaG_kJ_mol / (R * T)) 


def K_prime(K0, P_products, P_reactants, nH_net=0):
    """Apparent K' from K₀ and binding polynomials (Table 6.2 net H⁺)."""
    return K0 * (P_products / P_reactants) / (Hplus ** nH_net)

Mg_free = 1*1e-3
K_free = 150*1e-3
class BindingPolynomials:
    """
    Binding polynomials (P) for major TCA reactants at fixed pH and [Mg2+].
    Based on reference species from Table 6.1 (I=0.17 M).
    """
    def __init__(self, Mg_free=Mg_free,  # 1 mM free Mg is typical in matrix
                 K_free=K_free):                 # approx free K ~150 mM
        self.H = Hplus
        self.Mg = Mg_free
        self.K = K_free
        
        # Association constants K = 10**-pK
        self.pKs = {
            # ATP (ref: ATP4-)
            'HATP': 6.59, 'MgATP': 3.82, 'KATP': 1.87,
            # ADP (ref: ADP3-)
            'HADP': 6.42, 'MgADP': 2.79, 'KADP': 1.53,
            # Pi (ref: HPO42-)
            'HPI': 6.71, 'MgPI': 1.69, 'KPI': 0.0074,
            # GTP (ref: GTP4-)
            'HGTP': 6.59, 'MgGTP': 3.82, 'KGTP': 1.87,
            # GDP (ref: GDP3-)
            'HGDP': 6.42, 'MgGDP': 2.79, 'KGDP': 1.53,
            # ACCOA
            'HACCOA': 8.13,
            # COAS
            'HCOAS': 8.13,
            # OAA
            'MgOAA': 0.0051,
            # CIT
            'HCIT': 5.63, 'MgCIT': 3.37, 'KCIT': 0.339,
            # ICIT
            'HICIT': 5.64, 'MgICIT': 2.46,
            # sum CO2
            'HCO3': 9.75,
            # SCOA
            'HSCOA': 3.96,
            # SUC
            'HSUC': 5.13, 'MgSUC': 1.17, 'KSUC': 0.503,
            # FUM
            'HFUM': 4.10,
            # MAL
            'HMAL': 4.75, 'KMAL': -0.107,'MgMAL': 1.55,
            # ASP
            'HASP': 3.65, 'MgASP': 2.32,
            # GLU
            'HGLU': 4.06, 'MgGLU': 1.82,
            # PYR
            'MgPYR': 0.962,
            }
        self.compute_all(verbose=True)

    def update_ions(self, Mg_free, K_free):
        """Refresh P_* when free [Mg2+] or [K+] change (Eq. 6.34, ion ODEs)."""
        self.Mg = float(Mg_free)
        self.K = float(K_free)
        self.compute_all(verbose=False)

    @staticmethod
    def _K_assoc(pK):
        """Dissociation constant K = 10^{-pK} (M)."""
        return 10.0 ** (-pK)

    def compute_all(self, verbose=False):
        """Pre-compute all binding polynomials"""
        self.P_ATP   = self._P_ATP()
        self.P_ADP   = self._P_ADP()
        self.P_PI    = self._P_PI()
        self.P_GTP   = self._P_GTP()
        self.P_GDP   = self._P_GDP()
        self.P_ACCOA = self._P_ACCOA()   # = 1.0
        self.P_COAS  = self._P_COAS()
        self.P_OAA   = self._P_OAA()
        self.P_CIT   = self._P_CIT()
        self.P_ICIT  = self._P_ICIT()
        self.P_AKG   = self._P_AKG()     # = 1.0
        self.P_CO3   = self._P_CO3()
        self.P_SCOA  = self._P_SCOA()
        self.P_SUC   = self._P_SUC()
        self.P_FUM   = self._P_FUM()
        self.P_MAL   = self._P_MAL()
        self.P_ASP   = self._P_ASP()
        self.P_GLU   = self._P_GLU()
        self.P_NAD   = self._P_NAD()     # = 1.0
        self.P_NADH  = self._P_NADH()    # = 1.0
        self.P_CoQ   = self._P_CoQ()     # = 1.0
        self.P_CoQH2 = self._P_CoQH2()   # = 1.0
        self.P_PYR   = self._P_PYR()
        
        
    def _P_ATP(self):
        H, Mg, K = self.H, self.Mg, self.K
        p = self.pKs
        KH=self._K_assoc(p['HATP'])
        KMg=self._K_assoc(p['MgATP'])
        KK=self._K_assoc(p['KATP'])
        return 1.0 + H / KH + Mg / KMg + K / KK
    def _P_ADP(self):
        H, Mg, K = self.H, self.Mg, self.K
        p = self.pKs
        KH = self._K_assoc(p['HADP'])
        KMg = self._K_assoc(p['MgADP'])
        KK = self._K_assoc(p['KADP'])
        return 1.0 + H / KH + Mg / KMg + K / KK
    def _P_PI(self):
        p = self.pKs
        H, Mg, K = self.H, self.Mg, self.K
        KH = self._K_assoc(p['HPI'])
        KMg = self._K_assoc(p['MgPI'])
        KK = self._K_assoc(p['KPI'])
        return 1.0 + H / KH + Mg / KMg + K / KK
    def _P_GTP(self):
        H, Mg, K = self.H, self.Mg, self.K
        p = self.pKs
        KH = self._K_assoc(p['HGTP'])
        KMg = self._K_assoc(p['MgGTP'])
        KK = self._K_assoc(p['KGTP'])
        return 1.0 + H / KH + Mg / KMg + K / KK
    def _P_GDP(self):
        H, Mg, K = self.H, self.Mg, self.K
        p = self.pKs
        KH = self._K_assoc(p['HGDP'])
        KMg = self._K_assoc(p['MgGDP'])
        KK = self._K_assoc(p['KGDP'])
        return 1.0 + H / KH + Mg / KMg + K / KK
    def _P_ACCOA(self):
        return 1.0
    def _P_COAS(self):
        H = self.H
        p = self.pKs
        KH = self._K_assoc(p['HCOAS'])
        return 1.0 + H / KH 
    def _P_OAA(self):
        Mg = self.Mg
        p = self.pKs
        KMg = self._K_assoc(p['MgOAA'])
        return 1.0 + Mg/KMg
    def _P_CIT(self):
        H, Mg, K = self.H, self.Mg, self.K
        p = self.pKs
        KH = self._K_assoc(p['HCIT'])
        KMg = self._K_assoc(p['MgCIT'])
        KK = self._K_assoc(p['KCIT'])
        return 1.0 + H/KH + Mg/KMg + K/KK
    def _P_ICIT(self):
        H, Mg = self.H, self.Mg
        p = self.pKs
        KH = self._K_assoc(p['HICIT'])
        KMg = self._K_assoc(p['MgICIT'])
        return 1.0 + H/KH + Mg/KMg
    def _P_AKG(self):
        """α-ketoglutarate — no additional species listed → P = 1"""
        return 1.0
    def _P_SCOA(self):
        H = self.H
        p = self.pKs
        KH = self._K_assoc(p['HSCOA'])
        return 1.0 + H/KH
    def _P_CO3(self):
        H = self.H
        p = self.pKs
        KH = self._K_assoc(p['HCO3'])
        return 1.0 + H/KH
    def _P_SUC(self):
        H, Mg ,K = self.H, self.Mg, self.K
        p = self.pKs
        KH = self._K_assoc(p['HSUC'])
        KMg = self._K_assoc(p['MgSUC'])
        KK = self._K_assoc(p['KSUC'])
        return 1.0 + H/KH + Mg/KMg + K/KK
    def _P_FUM(self):
        H = self.H
        p = self.pKs
        KH = self._K_assoc(p['HFUM'])
        return 1.0 + H/KH 
    def _P_MAL(self):
        H, Mg, K = self.H, self.Mg, self.K
        p = self.pKs # 
        KH = self._K_assoc(p['HMAL'])
        KMg = self._K_assoc(p['MgMAL'])
        KK = self._K_assoc(p['KMAL'])
        return 1.0 + H/KH + Mg/KMg + K/KK
    def _P_ASP(self):
        H, Mg = self.H, self.Mg
        p = self.pKs
        KH = self._K_assoc(p['HASP'])
        KMg = self._K_assoc(p['MgASP'])
        return 1.0 + H/KH + Mg/KMg
    def _P_GLU(self):
        H, Mg = self.H, self.Mg
        p = self.pKs
        KH = self._K_assoc(p['HGLU'])
        KMg = self._K_assoc(p['MgGLU'])
        return 1.0 + H/KH + Mg/KMg
    def _P_NAD(self):
        """No additional species listed → P = 1"""
        return 1.0
    def _P_NADH(self):
        """No additional species listed → P = 1"""
        return 1.0
    def _P_CoQ(self):
        """No additional species listed → P = 1"""
        return 1.0
    def _P_CoQH2(self):
        """No additional species listed → P = 1"""
        return 1.0
    def _P_PYR(self):
        Mg = self.Mg
        p = self.pKs
        KMg = self._K_assoc(p['MgPYR'])
        return 1.0 + Mg / KMg

    # (conc_key, P_attr, p_mg, p_h or None, p_k or None) — Eq. 6.21
    _MG_LIGAND_ROWS = (
        ("ATP", "P_ATP", "MgATP", "HATP", "KATP"),
        ("ADP", "P_ADP", "MgADP", "HADP", "KADP"),
        ("PI", "P_PI", "MgPI", "HPI", "KPI"),
        ("GTP", "P_GTP", "MgGTP", "HGTP", "KGTP"),
        ("GDP", "P_GDP", "MgGDP", "HGDP", "KGDP"),
        ("OAA", "P_OAA", "MgOAA", None, None),
        ("CIT", "P_CIT", "MgCIT", "HCIT", "KCIT"),
        ("ICIT", "P_ICIT", "MgICIT", "HICIT", None),
        ("MAL", "P_MAL", "MgMAL", "HMAL", "KMAL"),
        ("SUC", "P_SUC", "MgSUC", "HSUC", None),
        ("ASP", "P_ASP", "MgASP", "HASP", None),
        ("GLU", "P_GLU", "MgGLU", "HGLU", None),
        ("PYR", "P_PYR", "MgPYR", None, None),
    )
    # (conc_key, P_attr, p_k, p_h, p_mg) — Eq. 6.24
    _K_LIGAND_ROWS = (
        ("ATP", "P_ATP", "KATP", "HATP", "MgATP"),
        ("ADP", "P_ADP", "KADP", "HADP", "MgADP"),
        ("PI", "P_PI", "KPI", "HPI", "MgPI"),
        ("GTP", "P_GTP", "KGTP", "HGTP", "MgGTP"),
        ("GDP", "P_GDP", "KGDP", "HGDP", "MgGDP"),
        
        ("CIT", "P_CIT", "KCIT", "HCIT", "MgCIT"),
        ("MAL", "P_MAL", "KMAL", "HMAL", "MgMAL"),
        ("SUC", "P_SUC", "KSUC", "HSUC", "MgSUC"),
    )
    def bound_Mg(self, conc_dict):
        """Total bound Mg²⁺ (mol/L) — exact term from binding polynomial"""
        bound = 0.0
        bound += conc_dict.get("ATP", 0.0) * (self.Mg / 10**-self.pKs['MgATP']) / self.P_ATP
        bound += conc_dict.get("ADP", 0.0) * (self.Mg / 10**-self.pKs['MgADP']) / self.P_ADP
        bound += conc_dict.get("PI",  0.0) * (self.Mg / 10**-self.pKs['MgPI'])  / self.P_PI
        bound += conc_dict.get("GTP", 0.0) * (self.Mg / 10**-self.pKs['MgGTP']) / self.P_GTP
        bound += conc_dict.get("GDP", 0.0) * (self.Mg / 10**-self.pKs['MgGDP']) / self.P_GDP
        bound += conc_dict.get("OAA", 0.0) * (self.Mg / 10**-self.pKs['MgOAA']) / self.P_OAA
        bound += conc_dict.get("CIT", 0.0) * (self.Mg / 10**-self.pKs['MgCIT']) / self.P_CIT
        bound += conc_dict.get("ICIT",0.0) * (self.Mg / 10**-self.pKs['MgICIT'])/ self.P_ICIT
        bound += conc_dict.get("MAL", 0.0) * (self.Mg / 10**-self.pKs['MgMAL']) / self.P_MAL
        bound += conc_dict.get("ASP", 0.0) * (self.Mg / 10**-self.pKs['MgASP']) / self.P_ASP
        bound += conc_dict.get("GLU", 0.0) * (self.Mg / 10**-self.pKs['MgGLU']) / self.P_GLU
        bound += conc_dict.get("PYR", 0.0) * (self.Mg / 10**-self.pKs['MgPYR']) / self.P_PYR
        bound += conc_dict.get("SUC", 0.0) * (self.Mg / 10**-self.pKs['MgSUC']) / self.P_SUC
        return bound

    def bound_K(self, conc_dict):
        """Total bound K⁺ (mol/L)"""
        bound = 0.0
        bound += conc_dict.get("ATP", 0.0) * (self.K / 10**-self.pKs['KATP']) / self.P_ATP
        bound += conc_dict.get("ADP", 0.0) * (self.K / 10**-self.pKs['KADP']) / self.P_ADP
        bound += conc_dict.get("PI", 0.0) * (self.K / 10**-self.pKs['KPI']) / self.P_PI
        bound += conc_dict.get("GTP", 0.0) * (self.K / 10**-self.pKs['KGTP']) / self.P_GTP
        bound += conc_dict.get("GDP", 0.0) * (self.K / 10**-self.pKs['KGDP']) / self.P_GDP
        # below was missing originally in the code
        bound += conc_dict.get("CIT", 0.0) * (self.K / 10**-self.pKs['KCIT']) / self.P_CIT
        bound += conc_dict.get("MAL", 0.0) * (self.K / 10**-self.pKs['KMAL']) / self.P_MAL
        bound += conc_dict.get("SUC", 0.0) * (self.K / 10**-self.pKs['KSUC']) / self.P_SUC
        return bound

    def ion_binding_terms(self, conc_dict, dL_dt=None, Jt_M=0.0, Jt_K=0.0):
        """
        Beard §6.1.3 / §6.2.4 at fixed pH (d[H+]/dt = 0).

        Returns α_M, α_K, cross-partials, Φ^M, Φ^K, and bound totals for
        Eqs. 6.65–6.66 (coupled d[Mg2+]/dt, d[K+]/dt).
        """
        H, Mg, K = self.H, self.Mg, self.K
        pKs = self.pKs
        dL_dt = dL_dt or {}

        Mg_bound = 0.0
        K_bound = 0.0
        dMg_dMg = 0.0
        dMg_dK = 0.0
        dK_dK = 0.0
        dK_dMg = 0.0
        Phi_M = float(Jt_M)
        Phi_K = float(Jt_K)

        for key, p_attr, p_mg, p_h, p_k in self._MG_LIGAND_ROWS:
            L = conc_dict.get(key, 0.0)
            if L <= 0.0:
                continue
            P = getattr(self, p_attr)
            K_Mg = self._K_assoc(pKs[p_mg])
            Mg_bound += L * Mg / K_Mg / P

            buf = 1.0
            if p_h is not None:
                buf += H / self._K_assoc(pKs[p_h])
            if p_k is not None:
                buf += K / self._K_assoc(pKs[p_k])
            dMg_dMg += L * buf / (K_Mg * P * P)
            if p_k is not None:
                K_K = self._K_assoc(pKs[p_k])
                dMg_dK -= L * Mg / (K_Mg * K_K * P * P)

            dLi_dt = dL_dt.get(key, 0.0)
            if dLi_dt != 0.0:
                Phi_M -= (Mg / K_Mg / P) * dLi_dt

        for key, p_attr, p_k, p_h, p_mg in self._K_LIGAND_ROWS:
            L = conc_dict.get(key, 0.0)
            if L <= 0.0:
                continue
            P = getattr(self, p_attr)
            K_K = self._K_assoc(pKs[p_k])
            K_bound += L * K / K_K / P

            buf = 1.0
            if p_h is not None:
                buf += H / self._K_assoc(pKs[p_h])
            if p_mg is not None:
                buf += Mg / self._K_assoc(pKs[p_mg])
            dK_dK += L * buf / (K_K * P * P)
            if p_mg is not None:
                K_Mg = self._K_assoc(pKs[p_mg])
                dK_dMg -= L * K / (K_K * K_Mg * P * P)

            dLi_dt = dL_dt.get(key, 0.0)
            if dLi_dt != 0.0:
                Phi_K -= (K / K_K / P) * dLi_dt

        return {
            "Mg_bound": Mg_bound,
            "K_bound": K_bound,
            "alpha_M": 1.0 + dMg_dMg,
            "alpha_K": 1.0 + dK_dK,
            "dMg_dK": dMg_dK,
            "dK_dMg": dK_dMg,
            "Phi_M": Phi_M,
            "Phi_K": Phi_K,
        }

    def free_ion_rates(self, ion_terms):
        """Eqs. 6.65–6.66 (fixed pH; J_t^M, J_t^K in ion_terms)."""
        alpha_M = ion_terms["alpha_M"]
        alpha_K = ion_terms["alpha_K"]
        dMg_dK = ion_terms["dMg_dK"]
        dK_dMg = ion_terms["dK_dMg"]
        Phi_M = ion_terms["Phi_M"]
        Phi_K = ion_terms["Phi_K"]
        denom = alpha_M * alpha_K - dMg_dK * dK_dMg
        # denom = max(denom, 1e-12)
        dMg_dt = (alpha_K * Phi_M - dMg_dK * Phi_K) / denom
        dK_dt = (alpha_M * Phi_K - dK_dMg * Phi_M) / denom
        return dMg_dt, dK_dt

    def free_nucleotide_refs(self, ATP, ADP, GTP, GDP, AMP=0.0):
        """Unchelated (reference) nucleotide concentrations [fX] = [X]/P_X (Beard §6.2.3)."""
        return {
            "fATP": ATP / self.P_ATP,
            "fADP": ADP / self.P_ADP,
            "fGTP": GTP / self.P_GTP,
            "fGDP": GDP / self.P_GDP,
            "fAMP": AMP ,
        }


def _guard_denom(denom, enzyme_name):
    if denom < 1e-10:
        denom = 1e-10
    return denom

"""
================================ Reactions ==================================
"""
class PyruvateDehydrogenase:
    """
    PYR + COAS + NAD + H2O  ⇌  CO3 + ACCOA + NADH + H
    Hexa-uni ping-pong mechanism with product inhibition
    """
    def __init__(self, vmax, gibbs_energy_db, BP,
                 Km_PYR=38.3e-6,   # uM in the book, converted to M
                 Km_COAS=9.9e-6,
                 Km_NAD=60.7e-6,
                 Ki_ACCOA=40.2e-6,
                 Ki_NADH=40.0e-6):
        self.vmax = vmax
        self.db = gibbs_energy_db
        self.BP = BP
        self.Km_PYR = Km_PYR
        self.Km_COAS = Km_COAS
        self.Km_NAD = Km_NAD
        self.Ki_ACCOA = Ki_ACCOA
        self.Ki_NADH = Ki_NADH

    def Calc_K_eq(self):
        """Table 6.2 reaction (1): PYR + COAS + NAD + H2O ⇌ CO3 + ACCOA + NADH + H⁺."""
        deltaG = (
            self.db["CO3"] + self.db["ACCOA"] + self.db["NADH"]
            - self.db["PYR"] - self.db["COAS"] - self.db["NAD"] - self.db["H2O"]
        )
        K0 = K0_from_deltaG_kJ(deltaG)
        # print(K0, deltaG)
        # stop
        P_products = self.BP.P_CO3 * self.BP.P_ACCOA * self.BP.P_NADH
        P_reactants = self.BP.P_PYR * self.BP.P_COAS * self.BP.P_NAD
        return K_prime(K0, P_products, P_reactants, nH_net=1)
        
    def rate(self, PYR, COAS, NAD, ACCOA, NADH, CO3):

        A, B, C = PYR, COAS, NAD
        P, Q, R = CO3, ACCOA, NADH

        ai1 = 1 + ACCOA / self.Ki_ACCOA   # inhibition by ACCOA (competes with COAS)
        ai2 = 1 + NADH / self.Ki_NADH     # inhibition by NADH (competes with NAD)
        denom=(self.Km_NAD * ai2 * A * B +
         self.Km_COAS * ai1 * A * C +
         self.Km_PYR * B * C +
         A * B * C)

        # denom = _guard_denom(denom, self.__class__.__name__)
        J_forward = self.vmax * A * B * C / denom
        K_eq=self.Calc_K_eq()
        ABC=A*B*C
        # if ABC<1e-10:
        #     ABC=1e-10
        J_net = J_forward * (1 - (1 / K_eq )* (P * Q * R) / ABC)
        return J_net
        
class CitrateSynthase:
    """
    {ACCOA^0}+{OAA^{-2}} + {H2O}   ⇌  {CIT^{3-}} +COAS^- +2H^+
    Hexa-uni ping-pong mechanism with product inhibition
    """
    def __init__(self, vmax, gibbs_energy_db, BP,
                 Km_OAA=4e-6,   # M
                 Km_ACCOA=14e-6,
                 Ki_a=33.3e-6,
                 Ki_CIT=1600e-6,
                 Ki_ATP=900e-6, 
                 Ki_ADP=1800e-6,
                 Ki_AMP=6000e-6,
                 Ki_COAS=67e-6,
                 Ki_SCOA=140e-6):
        self.vmax = vmax
        self.db = gibbs_energy_db
        self.BP = BP
        self.Km_OAA = Km_OAA
        self.Km_ACCOA = Km_ACCOA
        self.Ki_a = Ki_a
        self.Ki_CIT = Ki_CIT
        self.Ki_ATP = Ki_ATP
        self.Ki_ADP = Ki_ADP
        self.Ki_AMP = Ki_AMP
        self.Ki_COAS = Ki_COAS
        self.Ki_SCOA = Ki_SCOA
        
    def Calc_K_eq(self):
        """Table 6.2 (2): ACCOA + OAA + H2O ⇌ CIT + COAS + 2 H⁺."""
        deltaG = (
            self.db["CIT"] + self.db["COAS"]
            - self.db["ACCOA"] - self.db["OAA"] - self.db["H2O"]
        )
        K0 = K0_from_deltaG_kJ(deltaG)
        P_products = self.BP.P_CIT * self.BP.P_COAS
        P_reactants = self.BP.P_ACCOA * self.BP.P_OAA
        return K_prime(K0, P_products, P_reactants, nH_net=2)

    def rate(self, OAA, ACCOA, COAS, CIT, fATP, fADP, fAMP, SCOA, PYR):
        A, B = OAA, ACCOA
        P, Q = COAS, CIT
        ai1 = 1 + CIT / self.Ki_CIT
        ai2 = (
            1 + fATP / self.Ki_ATP + fADP / self.Ki_ADP + fAMP / self.Ki_AMP
            + COAS / self.Ki_COAS + SCOA / self.Ki_SCOA
        )
        denom = (
            self.Ki_a * ai1 * self.Km_ACCOA
            + self.Km_OAA * ai1 * B
            + self.Km_ACCOA * ai2 * A
            + A * B
        )
        # denom = _guard_denom(denom, self.__class__.__name__)
        J_forward = self.vmax * A * B / denom
        
        K_eq=self.Calc_K_eq()
        AB=A*B
        # if AB<1e-10:
        #     AB=1e-10
            
        J_net = J_forward * (1 -  (P * Q ) / (AB* K_eq ))
        return J_net
      
class Aconitase:
    """
   CIT^{3−} ⇌ ICIT^{3−}
    """
    def __init__(self, vmax, gibbs_energy_db, BP,
                 Km_CIT=1161e-6,   # mM
                 Km_ICIT=434e-6
                 ):
        self.vmax = vmax
        self.db = gibbs_energy_db
        self.BP = BP
        self.Km_CIT = Km_CIT
        self.Km_ICIT = Km_ICIT
        
    def Calc_K_eq(self):
        """Table 6.2 (3): CIT ⇌ ICIT (no net H⁺)."""
        deltaG = self.db["ICIT"] - self.db["CIT"]
        K0 = K0_from_deltaG_kJ(deltaG)
        return K_prime(K0, self.BP.P_ICIT, self.BP.P_CIT, nH_net=0)
        
    def rate(self, CIT, ICIT):

            A = CIT
            P = ICIT
            K_eq=self.Calc_K_eq()
            
            vmaxr=self.vmax*self.Km_ICIT/(K_eq*self.Km_CIT)
            denom=(1+ A /self.Km_CIT + P / self.Km_ICIT )
            
            # denom = _guard_denom(denom, self.__class__.__name__)
            J_net = (self.vmax * A / self.Km_CIT - vmaxr * P / self.Km_ICIT) / denom
            return J_net

class IsocitrateDehydrogenase:
    """
    CIT^{3−} +NAD^+ +H2O ⇌ AKG^2−+NADH_0+CO_3^{2−}+2H^+
    """
    def __init__(self, vmax, gibbs_energy_db, BP,
                 Km_NAD=74e-6,   # mM
                 Km_ICIT=183e-6,
                 nH=3.0,
                 Kib=23.8e-6,
                 Kiq=29e-6,
                 Ki_ATP=91e-6,
                 Ka_ADP=50e-6):
        self.vmax = vmax
        self.db = gibbs_energy_db
        self.BP = BP
        self.Km_ICIT = Km_ICIT
        self.nH = nH
        self.Km_NAD = Km_NAD
        self.Kib = Kib
        self.Kiq = Kiq
        self.Ki_ATP = Ki_ATP
        self.Ka_ADP = Ka_ADP

    def Calc_K_eq(self):
        """Table 6.2 (4): ICIT + NAD + H2O ⇌ AKG + CO3 + NADH + 2 H⁺."""
        deltaG = (
            self.db["aKG"] + self.db["CO3"] + self.db["NADH"]
            - self.db["ICIT"] - self.db["NAD"] - self.db["H2O"]
        )
        K0 = K0_from_deltaG_kJ(deltaG)
        P_products = self.BP.P_AKG * self.BP.P_NADH * self.BP.P_CO3
        P_reactants = self.BP.P_ICIT * self.BP.P_NAD
        return K_prime(K0, P_products, P_reactants, nH_net=2)

    def _activation(self, fADP, fATP):
        if fADP <= 0:
            return 1.0
        return 1.0 + self.Ka_ADP / fADP * (1.0 + fATP / self.Ki_ATP)

    def rate(self, NAD, AKG, NADH, ICIT, fATP, fADP, CO3):
        """Eq. 6.44; fATP/fADP are unchelated (reference) concentrations."""
        # ai = self._activation(fADP, fATP)
        ai = 1.0 + (self.Ka_ADP / fADP) * (1.0 + fATP / self.Ki_ATP)
        icit_n = ICIT ** self.nH

        denom = (
            NAD * icit_n
            + (self.Km_ICIT ** self.nH) * ai * NAD
            + self.Km_NAD * (icit_n
                            + (self.Kib ** self.nH) * ai
                            +  ai * NADH * icit_n / self.Kiq)
        )
        
        # denom = _guard_denom(denom, self.__class__.__name__)
        J_forward = self.vmax * NAD * icit_n / denom
        K_eq = self.Calc_K_eq()
        AB = NAD * ICIT
        J_net = J_forward * (1.0 - (AKG * NADH * CO3 / (K_eq * AB)))
        return J_net

class aKetoglutarateDehydrogenase:
    """ AKG^{2−} + COAS^−  + NAD^+ + H2O ⇌S SCOA^− + NADH + CO_3^{2−} + H^+"""
    def __init__(self, vmax, gibbs_energy_db, BP,
             Km_AKG=80e-6,    # mM (Km for alpha-ketoglutarate)
             Km_COAS=55e-6,   # mM (Km for Coenzyme A)
             Km_NAD=21e-6,    # mM (Km for NAD)
             Ki_SCOA=6.9e-6,  # mM (Inhibition constant for Succinyl-CoA)
             Ki_NADH=0.60e-6, # mM (Inhibition constant for NADH)
             Ki_ATP=50e-6,    # mM (Inhibition constant for ATP)
             Ka_ADP=100e-6):
        self.vmax = vmax
        self.db = gibbs_energy_db
        self.BP = BP
        self.Km_AKG = Km_AKG
        self.Km_COAS = Km_COAS
        self.Km_NAD = Km_NAD
        self.Ki_SCOA = Ki_SCOA
        self.Ki_NADH = Ki_NADH
        self.Ki_ATP = Ki_ATP
        self.Ka_ADP = Ka_ADP

    def Calc_K_eq(self):
        """Table 6.2 (5): AKG + COAS + NAD + H2O ⇌ SCOA + CO3 + NADH + H⁺."""
        deltaG = (
            self.db["SCOA"] + self.db["CO3"] + self.db["NADH"]
            - self.db["aKG"] - self.db["COAS"] - self.db["NAD"] - self.db["H2O"]
        )
        K0 = K0_from_deltaG_kJ(deltaG)
        P_products = self.BP.P_SCOA * self.BP.P_NADH * self.BP.P_CO3
        P_reactants = self.BP.P_AKG * self.BP.P_COAS * self.BP.P_NAD
        return K_prime(K0, P_products, P_reactants, nH_net=1)

    def rate(self, NAD, AKG, NADH, COAS, SCOA, fADP, fATP, CO3):
        """Eq. 6.46 (ter-reactant ping-pong, same structure as PDH)."""
        # if fADP <= 0:
        #     ai = 1.0
        # else:
        ai = 1.0 + (self.Ka_ADP / fADP) * (1.0 + fATP / self.Ki_ATP)

        denom = (
            1 + ai * self.Km_AKG / AKG + 
            (self.Km_COAS / COAS) * (1 + SCOA / self.Ki_SCOA) +
             (self.Km_NAD / NAD) * (1 + NADH / self.Ki_NADH)
        )
        # denom = _guard_denom(denom, self.__class__.__name__)
        J_forward = self.vmax  / denom
        K_eq = self.Calc_K_eq()
        ABC = AKG * COAS * NAD
        J_net = J_forward * (1.0 - (CO3 * SCOA * NADH) / (K_eq * ABC))
        
        return J_net

class SuccinylCoASynthetase:
    """ SCOA^− + GDP^{3−} + PI^2− ⇌ SUC^{2−} +  GTP^{4−} + COAS^− + H^+"""
    def __init__(self, vmax, gibbs_energy_db, BP,
             Km_GDP = 16e-6,    # M (Km for alpha-ketoglutarate)
             Km_SCOA =55e-6,   # M (Km for Coenzyme A)
             Km_PI =660e-6,    # M (Km for NAD)
             Km_COAS =20e-6,  # M (Inhibition constant for Succinyl-CoA)
             Km_SUC =880e-6, # M (Inhibition constant for NADH)
             Km_GTP=11.1e-6,    # M (Inhibition constant for ATP)
             Ki_GDP = 5.5e-6,
             Ki_SCOA = 100e-6,
             Ki_PI = 2000e-6,
             Ki_COAS = 20e-6,
             Ki_SUC = 3000e-6,
             Ki_GTP = 11.1e-6):
        self.vmax = vmax
        self.db = gibbs_energy_db
        self.BP = BP
        self.Km_GDP = Km_GDP
        self.Km_SCOA = Km_SCOA
        self.Km_PI = Km_PI
        self.Km_COAS = Km_COAS
        self.Km_SUC = Km_SUC
        self.Km_GTP = Km_GTP
        self.Ki_GDP = Ki_GDP
        self.Ki_SCOA = Ki_SCOA
        self.Ki_PI = Ki_PI
        self.Ki_COAS = Ki_COAS
        self.Ki_SUC = Ki_SUC
        self.Ki_GTP = Ki_GTP

    def Calc_K_eq(self):
        """Table 6.2 (6): SCOA + GDP + Pi ⇌ SUC + GTP + COAS + H⁺."""
        deltaG = (
            self.db["SUC"] + self.db["GTP"] + self.db["COAS"]
            - self.db["SCOA"] - self.db["GDP"] - self.db["PI"]
        )
        K0 = K0_from_deltaG_kJ(deltaG)
        P_products = self.BP.P_SUC * self.BP.P_GTP * self.BP.P_COAS
        P_reactants = self.BP.P_SCOA * self.BP.P_GDP * self.BP.P_PI
        return K_prime(K0, P_products, P_reactants, nH_net=1)

    def rate(self, GDP, PI, SUC, GTP, COAS, SCOA):
        """Eq. 6.48 (ordered ter-ter; Collins et al. / Beard dXdT.m transcription)."""
        K_eq = self.Calc_K_eq()
        Vmf = self.vmax
        Vmr = (
            Vmf * self.Km_COAS * self.Ki_SUC * self.Ki_GTP 
            / (K_eq * self.Ki_GDP * self.Ki_SCOA * self.Km_PI)
            )
        a, b, c = GDP, SCOA, PI
        p, q, r = COAS, SUC, GTP
        Kia = self.Ki_GDP
        Kib = self.Ki_SCOA
        Kic = self.Ki_PI
        KmA = self.Km_GDP
        KmB = self.Km_SCOA
        KmC = self.Km_PI
        KmP = self.Km_COAS
        KmQ = self.Km_SUC
        KmR = self.Km_GTP
        Kip = self.Ki_COAS
        Kiq = self.Ki_SUC         
        Kir = self.Ki_GTP


        denom = (
            Vmr * Kia * Kib * KmC +
            Vmr * Kib * KmC * a +
            Vmr * Kia * KmB * c +
            Vmr * KmC * a * b +
            Vmr * KmB * a * c +
            Vmr * KmA * b * c +
            Vmr * a * b * c +

            (1 / K_eq) * (
                Vmf * Kir * KmQ * p +
                Vmf * Kiq * KmP * r +
                Vmf * KmR * p * q +
                Vmf * KmQ * p * r +
                Vmf * KmP * q * r +
                Vmf * p * q * r
            ) +

            (1 / (Kia * K_eq)) * (
                Vmf * KmQ * Kir * a * p +
                Vmf * KmR * a * p * q
            ) +

            (1 / Kir) * (
                Vmr * Kia * KmB * c * r +
                Vmr * KmA * b * c * r
            ) +

            (1 / (Kia * Kib * K_eq)) * (
                Vmf * KmQ * Kir * a * b * q +
                Vmf * KmR * a * b * p * q
            ) +

            (1 / (Kiq * Kir)) * (
                Vmr * Kia * KmB * c * q * r +
                Vmf * KmA * b * c * q * r     
            ) +

            (1 / (Kip * Kiq * Kir)) * (
                Vmr * KmA * Kic * b * p * q * r +
                Vmr * Kia * KmB * c * p * q * r +
                Vmf * KmA * b * c * p * q * r    
            ) +

            (1 / (Kia * Kib * Kic * K_eq)) * (
                Vmf * Kir * KmQ * a * b * c * p +
                Vmf * Kip * KmR * a * b * c * q +
                Vmf * KmR * a * b * c * p * q
            )
        )
        # denom = _guard_denom(denom, self.__class__.__name__)
        return Vmf * Vmr * (a * b * c - p * q * r / K_eq) / denom

class SuccinateDehydrogenase:
    """SUC^{2−} + CoQ^0 ⇌ FUM^{2−} + CoQH_2^0"""
    def __init__(self, vmax, gibbs_energy_db, BP,   
             Km_SUC = 467e-6, 
             Km_COQ = 480e-6, 
             Km_COQH2= 2.45e-6,
             Km_FUM = 1200e-6,
             Ki_FUM = 1275e-6,
             Ki_SUC = 120e-6,
             Ka_SUC= 450e-6,
             Ka_FUM = 375e-6,
             Ki_OAA = 1.5e-6):
        self.vmax = vmax
        self.db = gibbs_energy_db
        self.BP = BP
        self.Km_SUC = Km_SUC
        self.Km_COQ = Km_COQ
        self.Km_COQH2 = Km_COQH2
        self.Km_FUM = Km_FUM
        self.Ki_FUM = Ki_FUM
        self.Ki_SUC = Ki_SUC
        self.Ka_SUC = Ka_SUC
        self.Ka_FUM = Ka_FUM
        self.Ki_OAA = Ki_OAA

    def Calc_K_eq(self):
        """Table 6.2 (7): SUC + CoQ ⇌ FUM + CoQH2 (no net H⁺)."""
        deltaG = (
            self.db["FUM"] + self.db["CoQH2"]
            - self.db["SUC"] - self.db["CoQ"]
        )
        K0 = K0_from_deltaG_kJ(deltaG)
        return K_prime(K0, self.BP.P_FUM * self.BP.P_CoQH2, self.BP.P_SUC * self.BP.P_CoQ, nH_net=0)

    def rate(self, SUC, FUM, CoQ, CoQH2, OAA):
        K_eq = self.Calc_K_eq()
        vmaxr = (
            self.vmax * self.Km_COQH2 * self.Ki_FUM
            / (K_eq * self.Ki_SUC * self.Km_COQ)
        )
        ai = (
            (1 + OAA / self.Ki_OAA + SUC / self.Ka_SUC + FUM / self.Ka_FUM)
            / (1 + SUC / self.Ka_SUC + FUM / self.Ka_FUM)
        )
        denom = (
            vmaxr * self.Ki_SUC * self.Km_COQ * ai
            + vmaxr * self.Km_COQ * SUC
            + vmaxr * self.Km_SUC * ai * CoQ
            + self.vmax * self.Km_FUM * ai * CoQH2 / K_eq
            + self.vmax * self.Km_COQH2 * FUM / K_eq
            + vmaxr * SUC * CoQ
            + self.vmax * self.Km_FUM * SUC * CoQH2 / (K_eq * self.Ki_SUC)
            + vmaxr * self.Km_SUC * CoQ * FUM / K_eq
            + self.vmax * CoQH2 * FUM / K_eq
        )
        # denom = _guard_denom(denom, self.__class__.__name__)
        return self.vmax * vmaxr * (SUC * CoQ - CoQH2 * FUM / K_eq) / denom
        
class Fumarase:
    """FUM^{2−} + H_2O ⇌ MAL^{2−}"""
    def __init__(self, vmax, gibbs_energy_db, BP,
                 Km_FUM = 44.7e-6,      # M
                 Km_MAL = 197.7e-6,     # M  (this is KmP in the paper)
                 Ki_CIT = 3500e-6,      # competitive inhibition by citrate
                 Ki_ATP = 40e-6,        # inhibition by free (unchelated) ATP
                 Ki_ADP = 400e-6,       # inhibition by free ADP
                 Ki_GTP = 80e-6,        # inhibition by free GTP
                 Ki_GDP = 330e-6):      # inhibition by free GDP
        self.vmax = vmax
        self.db = gibbs_energy_db
        self.BP = BP
        self.Km_FUM = Km_FUM
        self.Km_MAL = Km_MAL
        self.Ki_CIT = Ki_CIT
        self.Ki_ATP = Ki_ATP
        self.Ki_ADP = Ki_ADP
        self.Ki_GTP = Ki_GTP
        self.Ki_GDP = Ki_GDP

    def Calc_K_eq(self):
        """Table 6.2 (8): FUM + H2O ⇌ MAL (no net H⁺)."""
        deltaG = self.db["MAL"] - self.db["FUM"] - self.db["H2O"]
        K0 = K0_from_deltaG_kJ(deltaG)
        return K_prime(K0, self.BP.P_MAL, self.BP.P_FUM, nH_net=0)

    def rate(self, fGDP, fGTP, fADP, fATP, FUM, MAL, CIT):
        K_eq = self.Calc_K_eq()
        vmaxr = self.vmax * self.Km_MAL / (K_eq * self.Km_FUM)
        ai = (
            1 + CIT / self.Ki_CIT + fATP / self.Ki_ATP + fADP / self.Ki_ADP
            + fGTP / self.Ki_GTP + fGDP / self.Ki_GDP
        )
        denom = self.Km_FUM * vmaxr * ai + vmaxr * FUM + self.vmax * MAL / K_eq
        # denom = _guard_denom(denom, self.__class__.__name__)
        return self.vmax * vmaxr * (FUM - MAL / K_eq) / denom
            
class MalateDehydrogenase:
    """ MAL^{2−}  + NAD^+ ⇌ OAA^{2−} + NADH^0 + H^+ """
    def __init__(self, vmax, gibbs_energy_db, BP,
                 Km_NAD = 90.55e-6,   # M
                 Km_MAL = 250e-6,     # M
                 Km_OAA = 6.13e-6,    #  M (this is KmP)
                 Km_NADH = 2.58e-6,   # M  (this is KmQ)
                 Ki_NAD = 279e-6,        # M
                 Ki_MAL = 360e-6,        # M
                 Ki_OAA = 5.5e-6,        # M
                 Ki_NADH = 3.18e-6,       # M
                 Ki_ATP = 183.2e-6,  
                 Ki_ADP = 394.4e-6,   
                 Ki_AMP = 420e-6):    
        self.vmax = vmax
        self.db = gibbs_energy_db
        self.BP = BP
        self.Km_NAD = Km_NAD
        self.Km_MAL = Km_MAL
        self.Km_OAA = Km_OAA
        self.Km_NADH = Km_NADH
        self.Ki_NAD = Ki_NAD
        self.Ki_MAL = Ki_MAL
        self.Ki_OAA = Ki_OAA
        self.Ki_NADH = Ki_NADH
        self.Ki_ATP = Ki_ATP
        self.Ki_ADP = Ki_ADP
        self.Ki_AMP = Ki_AMP

    def Calc_K_eq(self):
        """Table 6.2 (9): MAL + NAD ⇌ OAA + NADH + H⁺."""
        deltaG = (
            self.db["OAA"] + self.db["NADH"]
            - self.db["MAL"] - self.db["NAD"]
        )
        K0 = K0_from_deltaG_kJ(deltaG)
        P_products = self.BP.P_OAA * self.BP.P_NADH
        P_reactants = self.BP.P_MAL * self.BP.P_NAD
        return K_prime(K0, P_products, P_reactants, nH_net=1)

    def rate(self, NAD, MAL, OAA, NADH, fATP, fADP, fAMP):
        """Eq. 6.56; fATP/fADP/fAMP are unchelated concentrations."""
        K_eq = self.Calc_K_eq()
        ai = 1 + fATP / self.Ki_ATP + fADP / self.Ki_ADP + fAMP / self.Ki_AMP
        vmaxr = (
            self.vmax * self.Km_OAA * self.Ki_NADH
            / (K_eq * self.Ki_NAD * self.Km_MAL)
        )
        denom = (
            vmaxr * self.Ki_NAD * self.Km_MAL * ai
            + vmaxr * self.Km_MAL * NAD
            + vmaxr * self.Km_NAD * ai * MAL
            + self.vmax * self.Km_NADH * ai * OAA / K_eq
            + self.vmax * self.Km_OAA * NADH / K_eq
            + vmaxr * NAD * MAL
            + self.vmax * self.Km_NADH * self.Ki_NAD * NAD * OAA / K_eq
            + vmaxr * self.Km_NAD * self.Ki_NADH * MAL * NADH / K_eq
            + self.vmax * OAA * NADH / K_eq
            + vmaxr * self.Ki_OAA * NAD * MAL * OAA
            + self.vmax * self.Ki_MAL * MAL * OAA * NADH / K_eq
        )
        # denom = _guard_denom(denom, self.__class__.__name__)
        return self.vmax * vmaxr * (NAD * MAL - (OAA * NADH / K_eq)) / denom
    
class NucleosideDiphosphokinase:
    """ GTP^{4−} + ADP^{3−} ⇌ ATP^{4−} + GDP^{3−} """
    def __init__(self, vmax, gibbs_energy_db, BP,
                 Km_GTP = 111e-6,     # M
                 Km_ADP = 100e-6,     # M
                 Km_GDP = 260e-6,     # M  (KmP)
                 Km_ATP = 278e-6,     # M  (KmQ)
                 Kia = 170e-6,        # M
                 Kib = 143.6e-6,      # M
                 Kip = 146.6e-6,      # M
                 Kiq = 156.5e-6,      # M
                 Ki_AMP = 650e-6):    # M  (inhibition by free AMP)
        self.vmax = vmax
        self.db = gibbs_energy_db
        self.BP = BP
        self.Km_GTP = Km_GTP
        self.Km_ADP = Km_ADP
        self.Km_GDP = Km_GDP
        self.Km_ATP = Km_ATP
        self.Kia = Kia
        self.Kib = Kib
        self.Kip = Kip
        self.Kiq = Kiq
        self.Ki_AMP = Ki_AMP

    def Calc_K_eq(self):
        """Table 6.2 (10): GTP + ADP ⇌ ATP + GDP (no net H⁺)."""
        deltaG = (
            self.db["ATP"] + self.db["GDP"]
            - self.db["GTP"] - self.db["ADP"]
        )
        K0 = K0_from_deltaG_kJ(deltaG)
        return K_prime(
            K0, self.BP.P_ATP * self.BP.P_GDP, self.BP.P_ADP * self.BP.P_GTP, nH_net=0
        )

    def rate(self, GTP, ADP, GDP, ATP, fAMP):
        K_eq = self.Calc_K_eq()
        ai = 1 + fAMP / self.Ki_AMP
        vmaxr = (
            self.vmax * self.Km_ATP * self.Kip
            / (K_eq * self.Km_GDP * self.Kia)
        )
        denom = (
            vmaxr * self.Km_ADP * GTP
            + vmaxr * self.Km_GTP * ADP
            + vmaxr * GTP * ADP
            + self.vmax * self.Km_ATP * ai * GDP / K_eq
            + self.vmax * self.Km_GDP * ai * ATP / K_eq
            + self.vmax * GDP * ATP / K_eq
            + vmaxr * self.Km_GTP * self.Kiq * ADP * ATP / K_eq
            + self.vmax * self.Km_ATP * self.Kia * GTP * GDP / K_eq
        )
        # denom = _guard_denom(denom, self.__class__.__name__)
        return self.vmax * vmaxr * (GTP * ADP - ATP * GDP / K_eq) / denom

class AspartateAminotransferase:
    """ AKG^{−} + ASP^{−2} ⇌ OAA^{2−} + GLU^{−} """
    def __init__(self, vmax, gibbs_energy_db, BP,
                 Km_AKG = 3900e-6,   # mM   (KmA)
                 Km_ASP = 430e-6,    # mM   (KmB)
                 Km_OAA = 88e-6,     # mM   (KmP)
                 Km_GLU = 8900e-6,   # mM   (KmQ)
                 Kia = 3480e-6,      # mM
                 Kib = 50e-6,        # mM
                 Kip = 710e-6,       # mM
                 Kiq = 3480e-6):     # mM
        self.vmax = vmax
        self.db = gibbs_energy_db
        self.BP = BP
        self.Km_AKG = Km_AKG
        self.Km_ASP = Km_ASP
        self.Km_OAA = Km_OAA
        self.Km_GLU = Km_GLU
        self.Kia = Kia
        self.Kib = Kib
        self.Kip = Kip
        self.Kiq = Kiq

    def Calc_K_eq(self):
        """Table 6.2 (11): AKG + ASP ⇌ OAA + GLU (no net H⁺)."""
        deltaG = (
            self.db["OAA"] + self.db["GLU"]
            - self.db["aKG"] - self.db["ASP"]
        )
        K0 = K0_from_deltaG_kJ(deltaG)
        return K_prime(
            K0, self.BP.P_OAA * self.BP.P_GLU, self.BP.P_AKG * self.BP.P_ASP, nH_net=0
        )

    def rate(self, AKG, ASP, OAA, GLU):
        K_eq = self.Calc_K_eq()
        vmaxr = (
            self.vmax * self.Km_GLU * self.Kip
            / (K_eq * self.Km_OAA * self.Kia)
        )
        denom = (
            vmaxr * self.Km_ASP * AKG
            + vmaxr * self.Km_AKG * ASP
            + vmaxr * AKG * ASP
            + self.vmax * self.Km_GLU * OAA / K_eq
            + self.vmax * self.Km_OAA * GLU / K_eq
            + self.vmax * OAA * GLU / K_eq
            + vmaxr * self.Km_AKG * self.Kiq * ASP * GLU / K_eq
            + self.vmax * self.Km_GLU * self.Kia * AKG * OAA / K_eq
        )
        # denom = _guard_denom(denom, self.__class__.__name__)
        return self.vmax * vmaxr * (AKG * ASP - OAA * GLU / K_eq) / denom
 
   # === APPEND THIS CODE TO THE END OF "Only reactants.txt" ===


# This completes the TCA cycle model exactly as described in Beard Chapter 6.2.4
# (pages 152–154). It implements the ODEs (6.64), ion equations (6.65–6.66), 
# clamped metabolites, NAD/N0 and ADP/A0 relationships, J_DH, and reproduces 
# Figures 6.3 and 6.4. Steady states are obtained by long integration (easy to adjust).


# Constants from Beard §6.2.4 (exact values)
Wx = 0.6514          # L water / L mito
Ao = 10.0e-3         # total adenine nucleotides (M)
No = 2.97e-3         # total NAD pool (M)

# Fixed (clamped) concentrations exactly as stated in the book (§6.2.4)
fixed = {
    'PYR': 0.076e-3,     # mM
    'CO3': 21.4e-3,      # ΣCO2
    'CoQ': 0.97e-3,
    'CoQH2': 0.38e-3,
    'PI': 1.8e-3,
    'ASP': 0.06e-9,      # 0.06 nM
    'GLU': 0.06e-3,
}

"""
    TCA cycle model replicating Beard §6.2.4 exactly.
    State vector y (14 components):
        [0] ACCOA, [1] CIT, [2] ICIT, [3] AKG, [4] SCOA, [5] COAS,
        [6] SUC, [7] FUM, [8] MAL, [9] OAA, [10] GTP, [11] GDP,
"""


class TCAModel:
    def __init__(self):
        self.BP = BindingPolynomials(Mg_free=Mg_free, K_free=K_free)#beardda's code: Mg_free=1.2e-3, K_free=0.070
        self.pdh     = PyruvateDehydrogenase(vmax=vmaxes["PDH"]["vmax"],     gibbs_energy_db=gibbs_energy_db, BP=self.BP)
        self.cit_syn = CitrateSynthase(vmax=vmaxes["CIT_SYN"]["vmax"], gibbs_energy_db=gibbs_energy_db, BP=self.BP)
        self.acon    = Aconitase(vmax=vmaxes["ACON"]["vmax"],          gibbs_energy_db=gibbs_energy_db, BP=self.BP)
        self.icit    = IsocitrateDehydrogenase(vmax=vmaxes["ICIT"]["vmax"], gibbs_energy_db=gibbs_energy_db, BP=self.BP)
        self.akgd    = aKetoglutarateDehydrogenase(vmax=vmaxes["aKGD"]["vmax"], gibbs_energy_db=gibbs_energy_db, BP=self.BP)
        self.succoa  = SuccinylCoASynthetase(vmax=vmaxes["SUCCoA"]["vmax"], gibbs_energy_db=gibbs_energy_db, BP=self.BP)
        self.sucd    = SuccinateDehydrogenase(vmax=vmaxes["SUCD"]["vmax"], gibbs_energy_db=gibbs_energy_db, BP=self.BP)
        self.fum     = Fumarase(vmax=vmaxes["FUM"]["vmax"],          gibbs_energy_db=gibbs_energy_db, BP=self.BP)
        self.mal     = MalateDehydrogenase(vmax=vmaxes["MAL"]["vmax"], gibbs_energy_db=gibbs_energy_db, BP=self.BP)
        self.ndp     = NucleosideDiphosphokinase(vmax=vmaxes["NDP"]["vmax"], gibbs_energy_db=gibbs_energy_db, BP=self.BP)
        self.aspamin = AspartateAminotransferase(vmax=vmaxes["ASPAMIN"]["vmax"], gibbs_energy_db=gibbs_energy_db, BP=self.BP)

    def _get_concentrations(self, y, nad_ratio, adp_ratio):
        # metab = np.clip(y[0:12], 1e-12, None)
        # Mg = max(y[12], 1e-6)
        # K  = max(y[13], 1.0)
        # print(y)
        metab = y
        Mg = metab[12]
        K  = metab[13]
        self.BP.update_ions(Mg, K)

        ATP = (1 - adp_ratio) * Ao
        ADP = adp_ratio * Ao
        NAD = nad_ratio * No
        NADH = No - NAD
        GTP = metab[10]
        GDP = metab[11]
        AMP = 0.0

        nuc = self.BP.free_nucleotide_refs(ATP, ADP, GTP, GDP, AMP)

        conc_dict = {
            'ACCOA': metab[0], 'CIT': metab[1], 'ICIT': metab[2], 'aKG': metab[3],
            'SCOA': metab[4], 'COAS': metab[5], 'SUC': metab[6], 'FUM': metab[7],
            'MAL': metab[8], 'OAA': metab[9], 'GTP': GTP, 'GDP': GDP,
            'ATP': ATP, 'ADP': ADP, 'PI': fixed['PI'],
            'ASP': fixed['ASP'], 'GLU': fixed['GLU'], 'PYR': fixed['PYR']
        }
        return metab, Mg, K, nuc, ATP, ADP, NAD, NADH, conc_dict

    def rhs(self, t, y, nad_ratio, adp_ratio):
        metab, Mg, K, nuc, ATP, ADP, NAD, NADH, conc_dict = self._get_concentrations(y, nad_ratio, adp_ratio)

        Jpdh  = self.pdh.rate(PYR=fixed['PYR'], CO3=fixed['CO3'], COAS=metab[5], NADH=NADH, NAD=NAD, ACCOA=metab[0])
        Jcits = self.cit_syn.rate(COAS=metab[5], OAA=metab[9], ACCOA=metab[0], CIT=metab[1], SCOA=metab[4], PYR=fixed['PYR'], fATP=nuc["fATP"], fADP=nuc["fADP"], fAMP=nuc["fAMP"])
        Jacon = self.acon.rate(CIT=metab[1], ICIT=metab[2])
        Jisod = self.icit.rate(CO3=fixed['CO3'], AKG=metab[3], NADH=NADH, NAD=NAD, ICIT=metab[2], fATP=nuc["fATP"], fADP=nuc["fADP"])
        Jakgd = self.akgd.rate(CO3=fixed['CO3'], COAS=metab[5], SCOA=metab[4], AKG=metab[3], NADH=NADH, NAD=NAD, fADP=nuc["fADP"], fATP=nuc["fATP"])
        Jscs  = self.succoa.rate(PI=fixed['PI'], SUC=metab[6], COAS=metab[5], SCOA=metab[4], GTP=metab[10], GDP=metab[11])
        Jsdh  = self.sucd.rate(SUC=metab[6], FUM=metab[7], CoQ=fixed['CoQ'], CoQH2=fixed['CoQH2'], OAA=metab[9])
        Jfum  = self.fum.rate(FUM=metab[7], MAL=metab[8], CIT=metab[1], fGTP=nuc["fGTP"], fADP=nuc["fADP"], fGDP=nuc["fGDP"], fATP=nuc["fATP"])
        Jmdh  = self.mal.rate(NAD=NAD, MAL=metab[8], OAA=metab[9], NADH=NADH, fATP=nuc["fATP"], fADP=nuc["fADP"], fAMP=nuc["fAMP"])
        Jndk  = self.ndp.rate(GTP=metab[10], ADP=ADP, GDP=metab[11], ATP=ATP, fAMP=nuc["fAMP"])
        Jaat  = self.aspamin.rate(AKG=metab[3], ASP=fixed['ASP'], OAA=metab[9], GLU=fixed['GLU'])

        inv_Wx = 1.0 / Wx
        dydt_metab = np.array([
            (-Jcits + Jpdh) * inv_Wx,
            (+Jcits - Jacon) * inv_Wx,
            (+Jacon - Jisod) * inv_Wx,
            (+Jisod - Jakgd - Jaat) * inv_Wx,
            (+Jakgd - Jscs) * inv_Wx,
            (-Jpdh - Jakgd + Jscs + Jcits) * inv_Wx,
            (+Jscs - Jsdh) * inv_Wx,
            (+Jsdh - Jfum) * inv_Wx,
            (+Jfum - Jmdh) * inv_Wx,
            (-Jcits + Jmdh + Jaat) * inv_Wx,
            (+Jscs - Jndk) * inv_Wx,
            (-Jscs + Jndk) * inv_Wx,
        ])#*0.001#for unit continuity?

        dL_dt_dict = {k: dydt_metab[i] for i, k in enumerate(['ACCOA','CIT','ICIT','aKG','SCOA','COAS','SUC','FUM','MAL','OAA','GTP','GDP'])}
        dL_dt_dict.update({'ATP':0, 'ADP':0, 'PI':0, 'ASP':0, 'GLU':0, 'PYR':0})
        ion_terms = self.BP.ion_binding_terms(conc_dict, dL_dt=dL_dt_dict, Jt_M=0.0, Jt_K=0.0)
        dMg_dt, dK_dt = self.BP.free_ion_rates(ion_terms)

        return np.concatenate([dydt_metab, [dMg_dt, dK_dt]])

    def J_DH(self, y, nad_ratio, adp_ratio):
        metab, _, _, nuc, _, _, NAD, NADH, _ = self._get_concentrations(y, nad_ratio, adp_ratio)
        Jpdh  = self.pdh.rate(PYR=fixed['PYR'], CO3=fixed['CO3'], COAS=metab[5], NADH=NADH, NAD=NAD, ACCOA=metab[0])
        Jisod = self.icit.rate(CO3=fixed['CO3'], AKG=metab[3], NADH=NADH, NAD=NAD, ICIT=metab[2], fATP=nuc["fATP"], fADP=nuc["fADP"])
        Jakgd = self.akgd.rate(CO3=fixed['CO3'], COAS=metab[5], SCOA=metab[4], AKG=metab[3], NADH=NADH, NAD=NAD, fADP=nuc["fADP"], fATP=nuc["fATP"])
        Jmdh  = self.mal.rate(NAD=NAD, MAL=metab[8], OAA=metab[9], NADH=NADH, fATP=nuc["fATP"], fADP=nuc["fADP"], fAMP=nuc["fAMP"])
        return Jpdh + Jisod + Jakgd + Jmdh

# # Fast steady-state finder
# def find_steady_state(model, nad_ratio, adp_ratio, y0_guess=None):
#     if y0_guess is None or not np.all(np.isfinite(y0_guess)):
#         y0_guess = np.array([0.2e-3] * 12 + [1.0e-3, 150.0e-3])

#     # Use stiff solver directly (BDF) — best for this biochemical model
#     sol = solve_ivp(model.rhs, [0, 300], y0_guess,
#                     args=(nad_ratio, adp_ratio),
#                     method='BDF', rtol=1e-10, atol=1e-13, max_step=5.0)          
#     return sol.y[:, -1]

def find_steady_state(
    model,
    nad_ratio,
    adp_ratio,
    y0_guess=None,
    residual_tol=1e-6,
    max_total_time=2000.0,
    chunk_time=5
):

    if y0_guess is None :
        # From GitHub Quasi_SteadyExperiments at T=37
        # y0_guess = np.array([
        #     1e-9,   # ACCOA
        #     1e-9,   # CIT
        #     1e-9,   # ICIT
        #     1e-9,   # aKG
        #     1e-9,   # SCOA
        #     2e-3  - 1e-9,   # COAS
        #     1e-9,   # SUC
        #     1e-9,   # FUM
        #     1e-9,   # MAL
        #     1e-9,  # OAA 
        #     2e-3 - 1e-9,   # GTP
        #     1e-9,   # GDP
        #     Mg_free,   # 1 mM
        #     K_free     # 150  mM
        # ])
        y0_guess = np.array([
            0.2e-3,   # ACCOA
            0.2e-3,    # CIT
            0.2e-3,    # ICIT
            0.2e-3,    # AKG
            0.2e-3,   # SCOA
            0.2e-3,    # COAS
            0.2e-3,    # SUC
            0.2e-3,   # FUM
            0.2e-3,    # MAL
            0.2e-3,      # OAA
            0.2e-3,    # GTP
            0.2e-3,    # GDP
            Mg_free,    # Mg
            K_free      # K
        ])

    y_current = y0_guess.copy()

    t0 = 0.0

    while t0 < max_total_time:

        sol = solve_ivp(
            model.rhs,
            [t0, t0 + chunk_time],
            y_current,
            args=(nad_ratio, adp_ratio),
            method='BDF',
            rtol=1e-10,
            atol=1e-13,
            max_step=5.0
        )

        y_current = sol.y[:, -1]

        rhs_now = model.rhs(
            sol.t[-1],
            y_current,
            nad_ratio,
            adp_ratio
        )

        residual = np.max(np.abs(rhs_now))

        print(
            f"t = {sol.t[-1]:8.2f} s | "
            f"steady-state residual = {residual:.3e}",
            end="\n"
        )

        if residual < residual_tol:
            # print(
            #     f"\nSteady state reached at t = {sol.t[-1]:.2f} s "
            #     f"(residual = {residual:.3e})"
            # )
            return y_current

        t0 += chunk_time

    print(
        f"\nWARNING: steady state not reached "
        f"(final residual = {residual:.3e})"
    )

    return y_current

def plot_figure_6_3(model):
    ''' x-axis = [ADP]/A0
        y-axis = [NAD]/N0
        z-axis = J_DH'''
    # Safer grid range (avoids extreme low values that cause stiffness)
    nad_ratios = np.linspace(0.1, 1.0, 11)
    adp_ratios = np.linspace(0.1, 1.0, 11)
    ADP_mesh, NAD_mesh = np.meshgrid(
                        adp_ratios,
                        nad_ratios,
                        indexing='ij'
                    )
    J_DH_mesh = np.zeros_like(NAD_mesh)

    y_ss = None
    total = len(adp_ratios) * len(nad_ratios)
    count = 0
    for i, ar in enumerate(adp_ratios):
        for j, nr in enumerate(nad_ratios):
            y_ss = find_steady_state(model=model, nad_ratio=nr, adp_ratio=ar, y0_guess=y_ss)
            # J values return mol/s/Lmito, hence coverted to mmol/s/Lmito for plots
            J_DH_mesh[i, j] = model.J_DH(y=y_ss, nad_ratio=nr, adp_ratio=ar)*1e3
            count += 1
            print(f"  Progress: {count}/{total} | NAD={nr:.3f} ADP={ar:.3f}", end="\r")
    print("\n")

    fig = plt.figure(figsize=(14, 14))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface( ADP_mesh, NAD_mesh, J_DH_mesh, cmap='viridis', alpha=0.8)
    ax.set_xlabel('[ADP]/A₀')
    ax.set_ylabel('[NAD]/N₀')
    ax.set_zlabel('J_DH (mmol s⁻¹ (L mito)⁻¹)')
    #ax.set_title('Figure 6.3: Steady-state NADH production rate')
    # plt.colorbar(surf, ax=ax, label='J_DH')
    ax.contour( ADP_mesh, NAD_mesh, J_DH_mesh, levels=[0.3, 0.6, 0.9, 1.2], colors='k', linewidths=0.8)
    plt.savefig('figure_6_3.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("Figure 6.3 saved as figure_6_3.png")



def plot_figure_6_4(model):
    adp_ratio = 0.5
    nad_initial = 0.20
    nad_final = 0.80
    y0 = find_steady_state(model, nad_initial, adp_ratio)

    t1 = np.linspace(0, 5, 500)
    sol1 = solve_ivp(model.rhs, [0, 5], y0, args=(nad_initial, adp_ratio),
                     t_eval=t1, method='BDF', rtol=1e-8, atol=1e-10)
                     
    # t2 = np.linspace(5, 20, 1500)
    t2 = np.linspace(5, 20, 1500)[1:]
    sol2 = solve_ivp(model.rhs, [5, 20], sol1.y[:, -1], args=(nad_final, adp_ratio),
                     t_eval=t2, method='BDF', rtol=1e-8, atol=1e-10)

    t = np.concatenate([sol1.t, sol2.t])
    y = np.hstack([sol1.y, sol2.y])

    Jpdh_vals = np.zeros(len(t))
    Jacon_vals = np.zeros(len(t))
    Jfum_vals = np.zeros(len(t))
    Jmdh_vals = np.zeros(len(t))
    for i in range(len(t)):
        ratio = nad_initial if t[i] < 5 else nad_final
        metab_i, _, _, nuc_i, _, _, NAD_i, NADH_i, _ = model._get_concentrations(y[:, i], ratio, adp_ratio)
        # J values return mol/s/Lmito, hence coverted to mmol/s/Lmito for plots
        Jpdh_vals[i] = model.pdh.rate(PYR=fixed['PYR'], CO3=fixed['CO3'], COAS=metab_i[5], NADH=NADH_i, NAD=NAD_i, ACCOA=metab_i[0])*1e3
        Jacon_vals[i] = model.acon.rate(CIT=metab_i[1], ICIT=metab_i[2])*1e3
        Jfum_vals[i] = model.fum.rate(FUM=metab_i[7], MAL=metab_i[8], CIT=metab_i[1], fGTP=nuc_i["fGTP"], fADP=nuc_i["fADP"], fGDP=nuc_i["fGDP"], fATP=nuc_i["fATP"])*1e3
        Jmdh_vals[i] = model.mal.rate(NAD=NAD_i, MAL=metab_i[8], OAA=metab_i[9], NADH=NADH_i, fATP=nuc_i["fATP"], fADP=nuc_i["fADP"], fAMP=nuc_i["fAMP"])*1e3

    fig, axs = plt.subplots(2, 2, figsize=(12, 9))
    axs = axs.flatten()
    
    axs[0].plot(t, Jpdh_vals, 'b-', label='PDH (rxn 1)')
    axs[1].plot(t, Jacon_vals, 'g-', label='Aconitase (rxn 3)')
    axs[2].plot(t, Jfum_vals, 'r-', label='Fumarase (rxn 8)')
    axs[3].plot(t, Jmdh_vals, 'm-', label='MDH (rxn 9)')
    for ax in axs:
        ax.axvline(5, color='k', linestyle='--', label='NAD step')
        ax.set_ylim([0.4, 0.9])
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Flux (mmol s⁻¹ (L mito)⁻¹)')
        ax.legend()
        ax.grid(True)
    #plt.suptitle('Figure 6.4: Response to NAD step increase at t=5 s')
    plt.tight_layout()
    plt.savefig('figure_6_4.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("Figure 6.4 saved as figure_6_4.png")

# === RUN THE FIGURES ===
if __name__ == "__main__":
    print("Initializing TCA model...")
    model = TCAModel()
    print("Generating Figure 6.3 (clean & fast grid)...")
    plot_figure_6_3(model)
    print("Generating Figure 6.4...")
    plot_figure_6_4(model)
    print("\n✅ Done! Both figures saved.")