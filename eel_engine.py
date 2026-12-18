# -*- coding: utf-8 -*-
"""
eel_engine.py — Κεντρική Μηχανή Υπολογισμών Σχεδιασμού ΕΕΛ
Άντισσα – Κάμπος – Γαββαθάς – Λιώτα (Δήμος Δυτικής Λέσβου), 1.000 ΙΚ
Συμβατό με: Σημειώσεις Τ.Ε.Ν.Υ.Α. (Β. Διαμαντής), Metcalf & Eddy (2003/2014),
ΚΥΑ 145116/2011 (Πίνακας 1 & Άρθρα 4, 5, 8), Οδηγία (ΕΕ) 2024/3019, FAO Paper 29.
"""
import math
import numpy as np

G = 9.81
RHO_W = 998.0  # kg/m3

def water_viscosity(T_c: float) -> float:
    """Δυναμικό ιξώδες νερού (Pa·s) σε θερμοκρασία T (°C)."""
    return 1.002e-3 * math.exp(-0.0245 * (T_c - 20.0))

def design_wwtp(
    PE: float = 1000.0,
    q_spec: float = 150.0,         # L/(PE*d)
    K_d: float = 1.5,
    K_h: float = 2.5,
    K_min: float = 0.25,
    T_ww: float = 20.0,            # °C (check 12°C winter, 20°C design, 24°C summer)
    COD_in: float = 500.0,         # mg/L
    BOD_in: float = 250.0,         # mg/L (corrected from typo 50)
    TSS_in: float = 250.0,         # mg/L
    NH4_in: float = 50.0,          # mg/L
    OrgN_in: float = 5.0,          # mg/L -> TN_in = 55 mg/L
    PO4_in: float = 5.0,           # mg/L
    BOD_e_target: float = 15.0,    # mg/L (limit <= 25)
    NH4_e_target: float = 2.0,     # mg/L
    TSS_e_target: float = 15.0,    # mg/L (limit <= 35)
    HRT_anox_h: float = 6.0,       # h (pre-anoxic zone, 20% of 30 h)
    HRT_aer_h: float = 24.0,       # h (extended aeration zone, 80% of 30 h)
    SRT_target_d: float = 25.0,    # d (20-40 d per Table 3)
    RAS_ratio: float = 1.0,        # 100% of Q_avg (within 50-150% per Table 3)
    IR_ratio: float = 2.5,         # Internal mixed-liquor recycle for MLE denitrification
    a_O2: float = 1.1,             # kgO2/kgBODr (p. 14)
    c_O2: float = 4.2,             # kgO2/kgNH4-N (p. 14)
    b20: float = 0.085,            # kgO2/(kgVSS*d) at 20°C (p. 14)
    theta: float = 1.04,           # temperature coefficient (1.03-1.06, p. 14)
    denit_O2_credit: bool = True,  # 2.86 kgO2 saved per kg NO3-N denitrified (M&E 2003)
    sae_ww: float = 1.6,           # kgO2/kWh for EPDM disc diffusers in wastewater (1.4-1.9, p. 14)
    eta_blower: float = 0.75,      # 75% (p. 14)
    olive_need_m3_str: float = 200.0, # m3/(stremma*yr) deficit drip irrigation in Lesvos
    reservoir_cap_m3: float = 18000.0, # Seasonal storage reservoir capacity (m3)
    fixed_volumes: dict = None     # Optional: pass fixed plant volumes for stress-test / winter check!
) -> dict:
    """Εκτελεί πλήρη διαστασιολόγηση (ή έλεγχο υφιστάμενης διαστασιολόγησης αν δοθεί fixed_volumes)."""

    # ------------------------------------------------------------------
    # 1. Παροχές & Φορτία
    # ------------------------------------------------------------------
    Q_avg_d = PE * q_spec / 1000.0        # m3/d
    Q_max_d = Q_avg_d * K_d               # m3/d
    Q_avg_h = Q_avg_d / 24.0              # m3/h
    Q_peak_h = Q_avg_d * K_h / 24.0       # m3/h
    Q_min_h = Q_avg_d * K_min / 24.0      # m3/h
    Q_peak_s = Q_peak_h / 3600.0          # m3/s

    TN_in = NH4_in + OrgN_in
    L_BOD_avg = Q_avg_d * BOD_in / 1000.0
    L_COD_avg = Q_avg_d * COD_in / 1000.0
    L_TSS_avg = Q_avg_d * TSS_in / 1000.0
    L_NH4_avg = Q_avg_d * NH4_in / 1000.0
    L_TN_avg = Q_avg_d * TN_in / 1000.0
    L_PO4_avg = Q_avg_d * PO4_in / 1000.0

    # ------------------------------------------------------------------
    # 2. Προεπεξεργασία: Περιστρεφόμενο Κόσκινο & Εφεδρική Εσχάρα
    # ------------------------------------------------------------------
    # Rotary drum fine screen (3 mm)
    qA_drum = 20.0   # m3/(m2*h)
    D_drum = 0.60    # m
    fA_drum = 0.30
    A_eff_drum = Q_peak_h / qA_drum
    L_drum_req = A_eff_drum / (fA_drum * math.pi * D_drum)
    L_drum_sel = 1.50 if fixed_volumes is None else fixed_volumes["L_drum"]

    # Manual bypass bar screen
    B_bar = 0.25     # m
    b_gap = 0.010    # 10 mm
    t_bar = 0.008    # 8 mm
    eps_bar = b_gap / (b_gap + t_bar) # 0.556
    va_bar = 0.40    # m/s design approach velocity
    H_bar = max(0.05, Q_peak_s / (va_bar * B_bar))
    va_actual = Q_peak_s / (B_bar * H_bar)
    vo_bar = Q_peak_s / (eps_bar * B_bar * H_bar)
    hL_bar_clean = (1.0 / 0.7) * (vo_bar**2 - va_actual**2) / (2.0 * G)
    # 50% clogging headloss
    vo_bar_50 = vo_bar / 0.5
    hL_bar_50 = (1.0 / 0.7) * (vo_bar_50**2 - va_actual**2) / (2.0 * G)

    # ------------------------------------------------------------------
    # 3. Αεριζόμενος Αμμοσυλλέκτης - Λιποσυλλέκτης (Πίνακας 1, σ. 6)
    # ------------------------------------------------------------------
    Q_peak_min = Q_peak_h / 60.0
    t_grit_target = 3.0 # min
    V_grit_req = Q_peak_min * t_grit_target
    if fixed_volumes is None:
        L_grit, W_grit, H_grit = 2.0, 0.80, 0.60
    else:
        L_grit, W_grit, H_grit = fixed_volumes["L_grit"], fixed_volumes["W_grit"], fixed_volumes["H_grit"]
    V_grit = L_grit * W_grit * H_grit  # 0.96 m3
    t_grit_actual = V_grit / Q_peak_min
    q_air_grit = 0.35 # m3/(min*m)
    Q_air_grit_m3h = q_air_grit * L_grit * 60.0 # 42 m3/h
    grit_L_d_avg = 15.0 * Q_avg_d / 1000.0
    grit_L_d_max = 15.0 * Q_max_d / 1000.0
    # Stokes check (d = 0.2 mm, rho_s = 2650 kg/m3)
    mu_T = water_viscosity(T_ww)
    d_sand = 0.0002 # m
    v_stokes = G * (2650.0 - RHO_W) * d_sand**2 / (18.0 * mu_T)
    Re_sand = RHO_W * v_stokes * d_sand / mu_T

    # ------------------------------------------------------------------
    # 4. Βιολογική Βαθμίδα: Προ-Ανοξική + Παρατεταμένος Αερισμός (MLE)
    # ------------------------------------------------------------------
    if fixed_volumes is None:
        V_anox = Q_avg_d * HRT_anox_h / 24.0   # 37.5 m3
        V_aer = Q_avg_d * HRT_aer_h / 24.0     # 150.0 m3
        H_bio = 3.50                           # m water depth (dP~370 mbar -> fits Fig. 5 K06-TD & avoids groundwater uplift)
        # Rectangular plug-flow geometry (2 parallel lanes or folded tank)
        # V_bio = 187.5 m3, H = 4.5 m -> A = 41.67 m2 -> W = 4.2 m, L_tot = 10.0 m (L_anox=2.0 m, L_aer=8.0 m)
        W_bio = 5.40
        L_anox = 2.00
        L_aer = 8.00
        V_anox = L_anox * W_bio * H_bio        # 37.8 m3
        V_aer = L_aer * W_bio * H_bio          # 151.2 m3
    else:
        V_anox = fixed_volumes["V_anox"]
        V_aer = fixed_volumes["V_aer"]
        H_bio = fixed_volumes["H_bio"]
        W_bio = fixed_volumes["W_bio"]
        L_anox = fixed_volumes["L_anox"]
        L_aer = fixed_volumes["L_aer"]

    V_bio = V_anox + V_aer                     # 189.0 m3
    HRT_anox_act = V_anox / Q_avg_h            # 6.05 h
    HRT_aer_act = V_aer / Q_avg_h              # 24.19 h
    HRT_bio_act = V_bio / Q_avg_h              # 30.24 h

    # Full Metcalf & Eddy (2003, Eq. 8-14 / 8-15) Solids Balance & Biomass Kinetics
    # Non-clarified municipal wastewater: nbVSS ≈ 45 mg/L, iTSS ≈ 50 mg/L
    Y_true = 0.60
    kd_20 = 0.06
    kd_T = kd_20 * (theta ** (T_ww - 20.0))
    fd = 0.15
    nbVSS_in = 0.18 * TSS_in  # 45 mg/L
    iTSS_in = 0.20 * TSS_in   # 50 mg/L

    BOD_rem_kgd = (BOD_in - BOD_e_target) / 1000.0 * Q_avg_d
    # Calculate solids production at SRT_target (or iterate if fixed MLSS)
    Y_obs_bio = Y_true / (1.0 + kd_T * SRT_target_d)
    Px_bio = Y_obs_bio * BOD_rem_kgd
    Px_debris = fd * kd_T * Px_bio * SRT_target_d
    # Nitrifiers biomass (small, Yn=0.12, kdn=0.08)
    NOx_nitrified_mgL = max(0.0, TN_in - NH4_e_target - 0.12 * (Px_bio + Px_debris) * 1000.0 / Q_avg_d - 1.5)
    Px_nit = (0.12 / (1.0 + 0.08 * (theta**(T_ww - 20.0)) * SRT_target_d)) * (NOx_nitrified_mgL / 1000.0 * Q_avg_d)
    Px_nbVSS = nbVSS_in / 1000.0 * Q_avg_d
    Px_iTSS = iTSS_in / 1000.0 * Q_avg_d

    Px_VSS = Px_bio + Px_debris + Px_nit + Px_nbVSS
    Px_TSS = Px_VSS + Px_iTSS  # Total sludge produced (kgTSS/d)
    Y_obs_total_TSS = Px_TSS / BOD_rem_kgd  # ~0.70 kgTSS/kgBODr (agrees with Fig. 8!)

    # Effluent TSS loss & Waste Activated Sludge (WAS)
    L_TSS_eff = Q_avg_d * TSS_e_target / 1000.0
    dX_WAS_TSS = max(0.0, Px_TSS - L_TSS_eff)

    # Consistent MLSS & MLVSS in V_bio for SRT_target_d
    # If fixed_volumes is passed (stress test), hold MLSS <= 4.5 kg/m3 and recompute actual SRT!
    MLSS_calc = (SRT_target_d * Px_TSS) / V_bio
    if fixed_volumes is not None and MLSS_calc > 4.5:
        MLSS = 4.5
        SRT_act = (MLSS * V_bio) / Px_TSS
    elif fixed_volumes is not None and MLSS_calc < 2.5:
        MLSS = 2.5
        SRT_act = (MLSS * V_bio) / Px_TSS
    else:
        MLSS = MLSS_calc
        SRT_act = SRT_target_d

    vss_ratio = Px_VSS / Px_TSS
    MLVSS = MLSS * vss_ratio
    SRT_aer = SRT_act * (V_aer / V_bio)

    # Minimum SRT for nitrification (Metcalf & Eddy 2003, Table 8-11)
    # mu_n_max(T) = 0.75 * 1.07^(T-20), DO=2.0 (Ko=0.5), NH4=2.0 (Kn=0.74), kdn=0.08*1.04^(T-20)
    mu_n_T = 0.75 * (1.07 ** (T_ww - 20.0)) * (NH4_e_target / (NH4_e_target + 0.74)) * (2.0 / (2.0 + 0.5)) - 0.08 * (1.04 ** (T_ww - 20.0))
    SRT_min_nit = (1.0 / mu_n_T) if mu_n_T > 0.01 else 99.0
    SF_nit = SRT_aer / SRT_min_nit

    OLR_bio = L_BOD_avg / V_bio
    OLR_aer = L_BOD_avg / V_aer
    FM_vss = L_BOD_avg / (MLVSS * V_bio)
    FM_mlss = L_BOD_avg / (MLSS * V_bio)

    # MLE Pre-Denitrification Nitrogen Balance (Metcalf & Eddy 2003, Ch. 8)
    # Fraction of NO3-N recycled to anoxic zone: R_tot = IR + RAS
    R_tot = IR_ratio + RAS_ratio
    NO3_e_mle = NOx_nitrified_mgL / (1.0 + R_tot)
    NO3_denit_mgL = NOx_nitrified_mgL - NO3_e_mle
    NO3_denit_kgd = NO3_denit_mgL / 1000.0 * Q_avg_d
    # Check carbon availability (need ~4.0-5.0 g BOD5 / g NO3-N denitrified)
    BOD_needed_denit_kgd = 4.5 * NO3_denit_kgd
    carbon_ok = L_BOD_avg >= BOD_needed_denit_kgd
    # Specific denitrification rate check (SDNR at T, M&E 2003: ~0.06-0.10 gNO3-N/gVSS.d at 20C, theta=1.026)
    SDNR_T = 0.075 * (1.026 ** (T_ww - 20.0))
    denit_capacity_kgd = SDNR_T * MLVSS * V_anox
    if NO3_denit_kgd > denit_capacity_kgd:
        NO3_denit_kgd = denit_capacity_kgd
        NO3_denit_mgL = NO3_denit_kgd * 1000.0 / Q_avg_d
        NO3_e_mle = NOx_nitrified_mgL - NO3_denit_mgL

    orgN_e = 1.5  # residual soluble non-biodegradable organic N (mg/L)
    TN_e = NH4_e_target + NO3_e_mle + orgN_e

    # ------------------------------------------------------------------
    # 5. Απαιτήσεις Οξυγόνου, Φυσητήρας (Σχ. 5) & Διαχυτήρες (Σχ. 6)
    # ------------------------------------------------------------------
    bT = b20 * (theta ** (T_ww - 20.0))

    def calc_O2(Q_d: float):
        od_bod = a_O2 * (BOD_in - BOD_e_target) / 1000.0 * Q_d
        od_nh4 = c_O2 * (NH4_in - NH4_e_target) / 1000.0 * Q_d
        od_resp = bT * MLVSS * V_aer  # Endogenous respiration in aerobic zone
        # Oxygen credit from pre-denitrification: 2.86 kgO2 / kg NO3-N reduced (M&E 2003)
        no3_red_q = NO3_denit_mgL / 1000.0 * Q_d
        od_credit = (2.86 * no3_red_q) if denit_O2_credit else 0.0
        od_gross = od_bod + od_nh4 + od_resp
        od_net = max(0.0, od_gross - od_credit)
        E_kWh_d = od_net / sae_ww
        P_kW = E_kWh_d / (24.0 * eta_blower)
        return dict(od_bod=od_bod, od_nh4=od_nh4, od_resp=od_resp, od_credit=od_credit,
                    od_gross=od_gross, od_net=od_net, E_kWh_d=E_kWh_d, P_kW=P_kW)

    O2_avg = calc_O2(Q_avg_d)
    O2_max = calc_O2(Q_max_d)
    # Also compute conservative O2 WITHOUT denitrification credit (matches course note formula p. 14)
    P_kW_no_credit_max = (O2_max["od_gross"] / sae_ww) / (24.0 * eta_blower)

    # Air flow calculation from Diffuser Spec Sheet (Fig. 6: H=4.5 m, submergence h_sub=4.2 m)
    # At q_diff = 4.0 m3/h per disc -> SOTE ≈ 8.2%/m -> SOTE_tot = 8.2 * 4.2 = 34.4% in clean water
    # Field factor alpha*F ≈ 0.50 (conservative with biofouling) -> AOTE ≈ 17.2%
    # 1 m3 air at standard conditions has ~0.278 kg O2
    h_sub = H_bio - 0.30  # 4.20 m
    SOTE_per_m = 8.0      # %/m at ~4 m3/h (Fig. 6 red curve)
    SOTE_clean = SOTE_per_m * h_sub / 100.0 # 0.336
    alpha_F = 0.50        # conservative wastewater + fouling factor
    AOTE = SOTE_clean * alpha_F             # 0.168
    O2_per_m3_air = 0.278 # kg O2 / Nm3 air

    Q_air_max_m3h = (O2_max["od_net"] / 24.0) / (AOTE * O2_per_m3_air)
    Q_air_avg_m3h = (O2_avg["od_net"] / 24.0) / (AOTE * O2_per_m3_air)
    # Blower discharge pressure: hydrostatic (4.2 m = 412 mbar) + diffuser headloss (22 mbar, Fig. 6) + piping (40 mbar) ≈ 474 mbar
    # Note: If H_bio = 3.5 m (submergence 3.2 m -> 314 + 22 + 34 = 370 mbar), fits directly inside Fig. 5 K06-TD (up to 400 mbar)!
    # Let's compute exact pressure and check!
    dp_hydro_mbar = RHO_W * G * h_sub / 100.0
    dp_diff_mbar = 22.0   # 2.2 kPa from Fig. 6 blue curve at 4 m3/h
    dp_pipe_mbar = 35.0
    dp_tot_mbar = dp_hydro_mbar + dp_diff_mbar + dp_pipe_mbar

    # Diffusers count (design at ~3.5-4.0 m3/h per diffuser at max air, min >= 2.0 m3/h per Fig. 6)
    q_diff_design = 4.0  # m3/h (within 2-10 m3/h, Fig. 6)
    N_diff = max(24, math.ceil(Q_air_max_m3h / q_diff_design)) if fixed_volumes is None else fixed_volumes["N_diff"]
    # Ensure minimum mixing air (at least 0.6 m3/(m2*h) or 2.0 m3/h/diffuser)
    q_diff_avg = Q_air_avg_m3h / N_diff
    q_diff_max = Q_air_max_m3h / N_diff

    # 24-hour Diurnal VFD Simulation (typical rural/small town diurnal profile)
    hours = np.arange(24)
    # Normalized diurnal flow factor (mean = 1.0, min = 0.25 at 03:00-04:00, max ~ 1.85 at 09:00 & 20:00)
    diurnal_q_factor = np.array([
        0.55, 0.38, 0.28, 0.25, 0.26, 0.35,
        0.65, 1.15, 1.65, 1.85, 1.55, 1.30,
        1.20, 1.25, 1.15, 0.95, 0.90, 1.05,
        1.35, 1.70, 1.60, 1.30, 0.95, 0.70
    ])
    diurnal_q_factor = diurnal_q_factor / np.mean(diurnal_q_factor)
    # Organic load follows flow with slightly dampened peak (tank buffer)
    diurnal_od_factor = 0.40 + 0.60 * diurnal_q_factor  # 40% baseline (endogenous + buffered), 60% load-following
    Q_24h = Q_avg_h * diurnal_q_factor
    P_24h_const = np.full(24, O2_max["P_kW"]) # Without VFD (fixed at design capacity)
    # With VFD + DO sensor: blower modulates down to 45% min speed (or intermittent aeration at night)
    P_24h_vfd = np.maximum(0.45 * O2_avg["P_kW"], O2_avg["P_kW"] * diurnal_od_factor)
    E_24h_const = float(np.sum(P_24h_const))
    E_24h_vfd = float(np.sum(P_24h_vfd))
    vfd_savings_pct = (1.0 - E_24h_vfd / E_24h_const) * 100.0

    # ------------------------------------------------------------------
    # 6. Δευτεροβάθμια Καθίζηση (Κυκλική — Πίνακας 6, σ. 18)
    # ------------------------------------------------------------------
    # Extended aeration limits (Table 6): SOR_avg 8-16 m3/(m2*d), SOR_peak <= 24-32 m3/(m2*d)
    # Solids loading: SLR_avg 1-5 kg/(m2*h), SLR_peak <= 7 kg/(m2*h)
    QR_h = RAS_ratio * Q_avg_h # 6.25 m3/h (100% of Q_avg)
    Q_sec_avg_h = Q_avg_h + QR_h
    Q_sec_peak_h = Q_peak_h + QR_h

    # Note: In M&E 2003, SOR is based on effluent flow Q (not Q+QR), while course notes p. 18 use (Q+QR)/A!
    # We design conservatively using the course notes definition (Q+QR)/A so BOTH formulas pass easily!
    SOR_design_d = 14.0  # m3/(m2*d) within 8-16
    SLR_design_h = 3.5   # kg/(m2*h) within 1-5

    if fixed_volumes is None:
        A_sec_1 = (Q_sec_avg_h * 24.0) / SOR_design_d
        A_sec_2 = (Q_sec_avg_h * MLSS) / SLR_design_h
        A_sec_peak_chk = (Q_sec_peak_h * 24.0) / 30.0 # ensure peak <= 30 < 32
        A_sec_req = max(A_sec_1, A_sec_2, A_sec_peak_chk)
        D_sec = math.ceil(math.sqrt(4.0 * A_sec_req / math.pi) * 2.0) / 2.0 # round up to nearest 0.5 m -> 5.5 m
        H_sec = 3.50 # m sidewater depth (standard M&E 3.5-4.5 m for secondary clarifiers)
    else:
        D_sec = fixed_volumes["D_sec"]
        H_sec = fixed_volumes["H_sec"]

    A_sec = math.pi * D_sec**2 / 4.0
    V_sec = A_sec * H_sec
    L_weir_sec = math.pi * D_sec
    SOR_avg_notes = (Q_sec_avg_h * 24.0) / A_sec
    SOR_peak_notes = (Q_sec_peak_h * 24.0) / A_sec
    SOR_peak_ME = (Q_peak_h * 24.0) / A_sec
    SLR_avg = (Q_sec_avg_h * MLSS) / A_sec
    SLR_peak = (Q_sec_peak_h * MLSS) / A_sec
    OFR_sec_peak = (Q_peak_h * 24.0) / L_weir_sec # m3/(m*d), limit <= 125-250
    HRT_sec_avg = V_sec / Q_sec_avg_h

    # ------------------------------------------------------------------
    # 7. Απολύμανση: Κύρια Χλωρίωση (NaOCl) & Συγκριτική UV (ΚΥΑ Πίν. 1)
    # ------------------------------------------------------------------
    # Design at Q_max_d (per course notes p. 21)
    Q_chl_h = Q_max_d / 24.0 # 9.375 m3/h
    t_chl_target = 60.0      # min (>= 30 min per KYA Table 1; conservative 60 min)
    if fixed_volumes is None:
        V_chl_req = Q_chl_h * (t_chl_target / 60.0) # 9.375 m3
        # Square basin 3.3 x 3.3 m, H = 1.0 m, 6 baffled channels of W = 0.50 m, L_flow = 20.0 m -> L/W = 40
        H_chl = 1.00
        W_chl = 0.56
        n_baffles = 6
        L_channel = 3.90
        L_chl_tot = n_baffles * L_channel # 23.4 m -> L/W = 41.8 >= 40
        V_chl = H_chl * W_chl * L_chl_tot # 13.10 m3 (t_peak=50.3 min, Ct_peak=42.8 -> harmonized with clarifier!)
    else:
        H_chl, W_chl, n_baffles, L_channel = (
            fixed_volumes["H_chl"], fixed_volumes["W_chl"],
            fixed_volumes["n_baffles"], fixed_volumes["L_channel"]
        )
        L_chl_tot = n_baffles * L_channel
        V_chl = H_chl * W_chl * L_chl_tot

    LW_chl = L_chl_tot / W_chl
    t_chl_maxd = (V_chl / Q_chl_h) * 60.0     # min at Q_max_d
    t_chl_peak = (V_chl / Q_peak_h) * 60.0    # min at Q_peak_h (still >= 39 min > 30 min!)
    C_res_chl = 0.85                          # mg/L free residual at exit (< 1.0 mg/L FAO 29 safe!)
    Ct_maxd = C_res_chl * t_chl_maxd          # ~55 mg*min/L (>= 30)
    Ct_peak = C_res_chl * t_chl_peak          # ~33 mg*min/L (>= 30 even at hourly peak!)
    # Chlorine dosing: ~5-8 mg/L total dose to leave 0.85 mg/L residual in nitrified secondary effluent
    dose_Cl2_mgL = 6.0
    Cl2_active_kgd = dose_Cl2_mgL * Q_avg_d / 1000.0
    NaOCl_12pct_Ld = Cl2_active_kgd / 0.14    # ~12.5% w/w NaOCl has ~140 g/L active Cl2

    # UV Alternative sizing (KYA Table 1: D >= 70 mWs/cm2 at EOL, UVT <= 50%)
    UV_I_eol = 8.0      # mW/cm2 effective average intensity at UVT=50%, EOL
    UV_t_exp = 10.0     # s at Q_peak_h
    UV_dose = UV_I_eol * UV_t_exp # 80 mWs/cm2 >= 70
    # E. coli log reduction check
    EC_sec = 1.0e5
    EC_lim = 200.0
    log_rem_req = math.log10(EC_sec / EC_lim) # 2.70 log

    # ------------------------------------------------------------------
    # 8. Γραμμή Ιλύος (Κεφάλαιο 5): Πάχυνση Βαρύτητας & Ηλιακές Κλίνες Ξήρανσης
    # ------------------------------------------------------------------
    X_was = 8.0        # kg/m3 (0.8% DS from clarifier underflow)
    Q_WAS_d = dX_WAS_TSS / X_was             # ~2.80 m3/d
    # Gravity thickener (thickens WAS from 0.8% to 2.5% DS)
    X_thick = 25.0     # kg/m3 (2.5% DS)
    Q_thick_d = dX_WAS_TSS / X_thick         # ~0.90 m3/d
    SLR_thick = 25.0   # kg/(m2*d) typical for WAS gravity thickener (M&E 2003: 20-30 kg/m2.d)
    A_thick_req = dX_WAS_TSS / SLR_thick
    D_thick = max(2.0, math.ceil(math.sqrt(4.0 * A_thick_req / math.pi) * 2.0) / 2.0) # 2.0 m
    H_thick = 3.0
    V_thick = math.pi * D_thick**2 / 4.0 * H_thick # 9.42 m3 (~3.4 d retention)

    # Solar / Covered Sludge Drying Beds (Lesvos climate: high solar radiation!)
    # M&E 2003: 100-150 kg DS/(m2*yr) for open/covered drying beds in Mediterranean climate
    sludge_annual_kgDS = dX_WAS_TSS * 365.0
    SLR_beds_yr = 120.0 # kg DS / (m2 * yr)
    A_beds_req = sludge_annual_kgDS / SLR_beds_yr # ~68 m2
    # Design 4 parallel beds of 4.0 m x 5.0 m = 80 m2 total (allowing rotational harvesting)
    n_beds = 4
    A_beds_sel = 80.0
    # Final dewatered cake at 30% DS (300 kg/m3)
    sludge_cake_m3_yr = sludge_annual_kgDS / 300.0
    sludge_cake_t_yr = sludge_cake_m3_yr * 1.05 # bulk density ~1.05 t/m3

    # ------------------------------------------------------------------
    # 9. 12μηνο Υδατικό & Αγρονομικό Ισοζύγιο (Ελαιώνας + Ταμιευτήρας + MAR)
    # ------------------------------------------------------------------
    # Monthly profile for Antissa-Kampos-Gavvathas-Liota:
    # Permanent = 804 PE (winter Oct-Apr), spring/autumn shoulder, peak Jul-Aug = 1000 PE (relative to PE parameter)
    scale_pe = PE / 1000.0
    months = ["Ιαν", "Φεβ", "Μαρ", "Απρ", "Μαΐ", "Ιουν", "Ιουλ", "Αυγ", "Σεπ", "Οκτ", "Νοε", "Δεκ"]
    days_m = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    # Monthly PE profile (5 settlements: 808 permanent winter baseline -> 1000 summer peak)
    pe_monthly = np.array([808, 808, 815, 845, 875, 935, 990, 1000, 915, 845, 808, 808]) * scale_pe
    # Net effluent available (~97% of influent after sludge losses)
    Q_eff_m3_m = pe_monthly * q_spec / 1000.0 * days_m * 0.97

    # Olive grove monthly irrigation fraction (FAO-56 Penman-Monteith for Aegean olive groves)
    irr_frac = np.array([0.0, 0.0, 0.0, 0.05, 0.14, 0.22, 0.26, 0.23, 0.10, 0.0, 0.0, 0.0])
    V_eff_yr = float(np.sum(Q_eff_m3_m))
    V_eff_summer = float(np.sum(Q_eff_m3_m[3:9])) # Apr-Sep
    V_eff_winter = V_eff_yr - V_eff_summer        # Oct-Mar

    # Keep 10% dead/safety reserve in reservoir (so pumps never cavitate/run dry!)
    V_dead = 0.10 * reservoir_cap_m3  # 1,800 m3 minimum reserve
    order = [9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7, 8] # Hydrological year Oct -> Sep

    def simulate_reservoir(area_str: float):
        dem = area_str * olive_need_m3_str * irr_frac
        st = np.zeros(12)
        mar = np.zeros(12)
        defic = np.zeros(12)
        cur = V_dead  # Starts Oct at dead/safety reserve
        for idx in order:
            net = cur + Q_eff_m3_m[idx] - dem[idx]
            if net > reservoir_cap_m3:
                mar[idx] = net - reservoir_cap_m3
                cur = reservoir_cap_m3
            elif net < V_dead:
                defic[idx] = V_dead - net
                cur = V_dead
            else:
                cur = net
            st[idx] = cur
        return dem, st, mar, defic

    # Binary search for exact maximum olive grove area with ZERO deficit above 10% safety reserve
    lo, hi = 0.0, (V_eff_yr / olive_need_m3_str) * 1.2
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        _, _, _, df_m = simulate_reservoir(mid)
        if np.sum(df_m) > 1e-3:
            hi = mid
        else:
            lo = mid
    olive_stremmata = lo
    olive_trees = olive_stremmata * 22.0 # ~22 trees/stremma (traditional 7x7 m spacing in Lesvos)
    V_irr_demand_m, storage, mar_m, deficit_m = simulate_reservoir(olive_stremmata)

    # Nitrogen agronomic balance (kg N / stremma / yr supplied by reclaimed water)
    N_supplied_kg_str = (olive_need_m3_str * TN_e) / 1000.0 # e.g. 200 * 14 / 1000 = 2.8 kg N/stremma/yr
    # Olive trees need ~6-10 kg N/stremma/yr -> supplies ~30-45% of fertilizer N safely with ZERO nitrate leaching!

    # MAR Infiltration Basin sizing (for winter surplus V_MAR_winter over 180 winter days)
    Q_MAR_avg_d = float(np.sum(mar_m)) / 180.0 if np.sum(mar_m) > 0 else 0.0
    # Alluvial sandy-loam hydraulic loading rate (conservative: 0.15 m/d = 150 L/m2.d, Asano et al. 2007)
    A_MAR_m2 = max(150.0, (Q_MAR_avg_d / 0.15) * 1.5) if Q_MAR_avg_d > 0 else 0.0 # 1.5x for alternating wet/dry cycles

    # ------------------------------------------------------------------
    # 10. Υδραυλικό Προφίλ ΕΕΛ (Στάθμη Εδάφους Γηπέδου = +28,00 m)
    # ------------------------------------------------------------------
    Z_ground = 28.00
    # Inlet chamber receives gravity main from Antissa/Kampos/Liota + force main from Gavvathas
    # Water surface elevations (m ASL):
    hydraulic_profile = [
        {"unit": "Φρεάτιο Εισόδου / Κατανομή", "wse_m": 29.60, "headloss_m": 0.00, "bottom_m": 28.40},
        {"unit": "Κόσκινο / Εσχάρωση", "wse_m": 29.40, "headloss_m": 0.20, "bottom_m": 28.60},
        {"unit": "Αεριζόμενος Αμμοσυλλέκτης", "wse_m": 29.15, "headloss_m": 0.25, "bottom_m": 28.55},
        {"unit": "Προ-Ανοξική Δεξαμενή (MLE)", "wse_m": 28.85, "headloss_m": 0.30, "bottom_m": 25.35},
        {"unit": "Δεξαμενή Παρατεταμένου Αερισμού", "wse_m": 28.70, "headloss_m": 0.15, "bottom_m": 25.20},
        {"unit": "Δευτεροβάθμια Καθίζηση", "wse_m": 28.25, "headloss_m": 0.45, "bottom_m": 24.75},
        {"unit": "Δεξαμενή Χλωρίωσης (Μαίανδρος)", "wse_m": 27.75, "headloss_m": 0.50, "bottom_m": 26.75},
        {"unit": "Ταμιευτήρας / Έξοδος Άρδευσης", "wse_m": 27.30, "headloss_m": 0.45, "bottom_m": 23.30},
    ]

    # Compliance flags (KYA 145116/2011 Table 1 + M&E 2003)
    checks = {
        "OLR_ok": 0.10 <= OLR_bio <= 0.30,
        "FM_ok": 0.04 <= FM_vss <= 0.10,
        "MLSS_ok": 2.0 <= MLSS <= 5.0,
        "SRT_ok": 20.0 <= SRT_act <= 40.0,
        "Nitrification_ok": SF_nit >= 1.5,
        "TN_limit_15_ok": TN_e <= 15.0,
        "SOR_peak_ok": SOR_peak_notes <= 32.0,
        "SLR_peak_ok": SLR_peak <= 7.0,
        "Chl_t_ok": t_chl_peak >= 30.0,
        "Chl_Ct_ok": Ct_peak >= 30.0,
        "Chl_LW_ok": LW_chl >= 40.0,
        "Chl_FAO_safe": C_res_chl <= 1.0,
        "UV_ok": UV_dose >= 70.0,
        "Carbon_denit_ok": carbon_ok
    }

    return {
        "inputs": {"PE": PE, "q_spec": q_spec, "T_ww": T_ww, "BOD_in": BOD_in, "NH4_in": NH4_in},
        "flows": {
            "Q_avg_d": Q_avg_d, "Q_max_d": Q_max_d, "Q_avg_h": Q_avg_h,
            "Q_peak_h": Q_peak_h, "Q_min_h": Q_min_h
        },
        "loads": {
            "BOD_kgd": L_BOD_avg, "COD_kgd": L_COD_avg, "TSS_kgd": L_TSS_avg,
            "NH4_kgd": L_NH4_avg, "TN_kgd": L_TN_avg, "PO4_kgd": L_PO4_avg
        },
        "screening": {
            "A_eff_drum": A_eff_drum, "L_drum_req": L_drum_req, "L_drum_sel": L_drum_sel, "D_drum": D_drum,
            "B_bar": B_bar, "H_bar": H_bar, "eps_bar": eps_bar, "vo_bar": vo_bar,
            "hL_clean_mm": hL_bar_clean * 1000, "hL_50_mm": hL_bar_50 * 1000
        },
        "grit": {
            "V_req": V_grit_req, "V_sel": V_grit, "L": L_grit, "W": W_grit, "H": H_grit,
            "t_actual_min": t_grit_actual, "Q_air_m3h": Q_air_grit_m3h,
            "grit_avg_Ld": grit_L_d_avg, "grit_max_Ld": grit_L_d_max,
            "v_stokes_mms": v_stokes * 1000, "Re_sand": Re_sand
        },
        "biological": {
            "V_anox": V_anox, "V_aer": V_aer, "V_bio": V_bio,
            "L_anox": L_anox, "L_aer": L_aer, "W_bio": W_bio, "H_bio": H_bio,
            "HRT_anox_h": HRT_anox_act, "HRT_aer_h": HRT_aer_act, "HRT_tot_h": HRT_bio_act,
            "MLSS": MLSS, "MLVSS": MLVSS, "vss_ratio": vss_ratio,
            "SRT_d": SRT_act, "SRT_aer_d": SRT_aer, "SRT_min_nit_d": SRT_min_nit, "SF_nit": SF_nit,
            "OLR_bio": OLR_bio, "OLR_aer": OLR_aer, "FM_vss": FM_vss, "FM_mlss": FM_mlss,
            "Px_VSS_kgd": Px_VSS, "Px_TSS_kgd": Px_TSS, "dX_WAS_kgd": dX_WAS_TSS,
            "Y_obs_total_TSS": Y_obs_total_TSS,
            "NOx_nit_mgL": NOx_nitrified_mgL, "NO3_denit_mgL": NO3_denit_mgL,
            "NO3_e_mgL": NO3_e_mle, "TN_e_mgL": TN_e, "BOD_e_mgL": BOD_e_target, "TSS_e_mgL": TSS_e_target
        },
        "aeration": {
            "bT": bT, "O2_avg": O2_avg, "O2_max": O2_max, "P_kW_no_credit_max": P_kW_no_credit_max,
            "h_sub_m": h_sub, "AOTE": AOTE, "Q_air_avg_m3h": Q_air_avg_m3h, "Q_air_max_m3h": Q_air_max_m3h,
            "dp_tot_mbar": dp_tot_mbar, "N_diff": N_diff, "q_diff_avg": q_diff_avg, "q_diff_max": q_diff_max,
            "hours": hours.tolist(), "Q_24h": Q_24h.tolist(),
            "P_24h_const": P_24h_const.tolist(), "P_24h_vfd": P_24h_vfd.tolist(),
            "E_24h_const_kWh": E_24h_const, "E_24h_vfd_kWh": E_24h_vfd, "vfd_savings_pct": vfd_savings_pct
        },
        "clarifier": {
            "D": D_sec, "H": H_sec, "A": A_sec, "V": V_sec, "L_weir": L_weir_sec,
            "QR_h": QR_h, "SOR_avg_notes": SOR_avg_notes, "SOR_peak_notes": SOR_peak_notes,
            "SOR_peak_ME": SOR_peak_ME, "SLR_avg": SLR_avg, "SLR_peak": SLR_peak,
            "OFR_peak": OFR_sec_peak, "HRT_avg_h": HRT_sec_avg
        },
        "disinfection": {
            "V_chl": V_chl, "H_chl": H_chl, "W_chl": W_chl, "n_baffles": n_baffles,
            "L_channel": L_channel, "L_tot": L_chl_tot, "LW_ratio": LW_chl,
            "t_maxd_min": t_chl_maxd, "t_peak_min": t_chl_peak,
            "C_res_mgL": C_res_chl, "Ct_maxd": Ct_maxd, "Ct_peak": Ct_peak,
            "Cl2_kgd": Cl2_active_kgd, "NaOCl_12pct_Ld": NaOCl_12pct_Ld,
            "UV_dose": UV_dose, "log_rem_req": log_rem_req
        },
        "sludge": {
            "Q_WAS_m3d": Q_WAS_d, "Q_thick_m3d": Q_thick_d, "D_thick": D_thick, "H_thick": H_thick, "V_thick": V_thick,
            "annual_kgDS": sludge_annual_kgDS, "A_beds_req": A_beds_req, "A_beds_sel": A_beds_sel, "n_beds": n_beds,
            "cake_m3_yr": sludge_cake_m3_yr, "cake_t_yr": sludge_cake_t_yr
        },
        "reuse_balance": {
            "months": months, "Q_eff_m3_m": Q_eff_m3_m.tolist(),
            "V_irr_demand_m": V_irr_demand_m.tolist(), "storage_m3": storage.tolist(),
            "mar_m3": mar_m.tolist(), "deficit_m3": deficit_m.tolist(),
            "V_eff_yr": V_eff_yr, "V_eff_summer": V_eff_summer, "V_eff_winter": V_eff_winter,
            "reservoir_cap_m3": reservoir_cap_m3, "V_MAR_yr": float(np.sum(mar_m)),
            "olive_stremmata": olive_stremmata, "olive_trees": olive_trees,
            "N_supplied_kg_str": N_supplied_kg_str, "A_MAR_m2": A_MAR_m2
        },
        "hydraulic_profile": hydraulic_profile,
        "checks": checks,
        "fixed_volumes_export": {
            "L_drum": L_drum_sel, "L_grit": L_grit, "W_grit": W_grit, "H_grit": H_grit,
            "V_anox": V_anox, "V_aer": V_aer, "H_bio": H_bio, "W_bio": W_bio, "L_anox": L_anox, "L_aer": L_aer,
            "N_diff": N_diff, "D_sec": D_sec, "H_sec": H_sec,
            "H_chl": H_chl, "W_chl": W_chl, "n_baffles": n_baffles, "L_channel": L_channel
        }
    }

if __name__ == "__main__":
    res = design_wwtp()
    print("Base 1000 PE checks:", res["checks"])
