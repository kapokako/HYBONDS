"""
bond_analyzer.py 
Entretien - Analyse Crédit 

Fonctionnalités :
  - Loxam / Picard
  - Pricing : prix dirty/clean, YTM, YTW, duration, convexité, DV01
  - Total Return 
  - Scénarios, P&L probabilisé
  - Matrice de total return (deltaSpread x deltaTaux) 
  - Break-even analysis
  - Génération d'un rapport 
 
"""

import math
import datetime
import argparse
import json
import sys
from pathlib import Path


# PRESETS 

PRESETS = {
    "loxam": {
        "bond": {
            "name":          "Loxam SAS SSN 6.375% Oct 2029",
            "issuer":        "Loxam SAS",
            "isin":          "XS2558627953",
            "coupon":        6.375,
            "coupon_freq":   2,
            "face":          100.0,
            "maturity":      datetime.date(2029, 10, 15),
            "call_schedule": [
                (datetime.date(2026, 10, 15), 103.188),
                (datetime.date(2027, 10, 15), 101.594),
                (datetime.date(2028, 10, 15), 100.000),
            ],
            "seniority":     "Senior Secured",
            "rating_sp":     "BB-",
            "rating_moodys": "B1",
            "sector":        "Equipment Rental",
            "currency":      "EUR",
            "notional_mEUR": 600,
        },
        "market": {
            "clean_price":     101.50,
            "oas_bps":         320,
            "rf_rate":         2.45,   # EUR 5Y swap rate
            "settlement_date": datetime.date(2026, 4, 25),
        },
        "credit": {
            "net_leverage":    4.3,
            "icr":             4.1,
            "fcf_mEUR":        310,
            "ebitda_mEUR":     953,
            "net_debt_mEUR":   4095,
            "outlook":         "Stable / Positif - deleveraging crédible vers 4.0x",
        },
    },
    "picard": {
        "bond": {
            "name":          "Picard Bondco SA SSN 5.375% Jul 2027",
            "issuer":        "Picard Bondco SA",
            "isin":          "XS1538935501",
            "coupon":        5.375,
            "coupon_freq":   2,
            "face":          100.0,
            "maturity":      datetime.date(2027, 7, 15),
            "call_schedule": [
                (datetime.date(2025, 7, 15), 102.688),
                (datetime.date(2026, 7, 15), 101.344),
            ],
            "seniority":     "Senior Secured",
            "rating_sp":     "B+",
            "rating_moodys": "B1",
            "sector":        "Food Retail",
            "currency":      "EUR",
            "notional_mEUR": 550,
        },
        "market": {
            "clean_price":     100.25,
            "oas_bps":         380,
            "rf_rate":         2.35,
            "settlement_date": datetime.date(2026, 4, 25),
        },
        "credit": {
            "net_leverage":    5.1,
            "icr":             3.2,
            "fcf_mEUR":        85,
            "ebitda_mEUR":     195,
            "net_debt_mEUR":   995,
            "outlook":         "Stable - levier élevé mais FCF positif, marché niche défensif",
        },
    },
}

DEFAULT_PRESET = "loxam"


#  PRICING 


def years_between(d1: datetime.date, d2: datetime.date) -> float:
    """Fraction d'année en convention Actual/365.25"""
    return max(0.0, (d2 - d1).days / 365.25)


def generate_coupon_dates(bond: dict, settlement: datetime.date) -> list:
    """
    Génère toutes les dates de paiement de coupon futures + maturite
    """
    freq   = bond["coupon_freq"]
    months = 12 // freq
    maturity = bond["maturity"]
    dates = []
    d = maturity

    while d > settlement:
        dates.append(d)
        m, y = d.month - months, d.year
        while m <= 0:
            m += 12
            y -= 1
        #  fin de mois
        import calendar
        last = calendar.monthrange(y, m)[1]
        d = d.replace(year=y, month=m, day=min(d.day, last))

    return sorted(dates)


def cashflows(bond: dict, settlement: datetime.date) -> list:
    """[(date, montant)] - tous les flux futurs """
    dates    = generate_coupon_dates(bond, settlement)
    cpn      = bond["coupon"] / bond["coupon_freq"]
    face     = bond["face"]
    cfs = []
    for dt in dates:
        if dt > settlement:
            amt = cpn + (face if dt == bond["maturity"] else 0.0)
            cfs.append((dt, amt))
    return cfs


def dirty_price(bond: dict, settlement: datetime.date, ytm_pct: float) -> float:
    """Prix dirty = somme des flux actualisés au taux ytm"""
    r   = ytm_pct / 100.0
    cfs = cashflows(bond, settlement)
    return sum(cf / ((1 + r) ** years_between(settlement, dt)) for dt, cf in cfs)


def accrued_interest(bond: dict, settlement: datetime.date) -> float:
    """Interets = coupon x (jours depuis dernier coupon / jours période)."""
    freq      = bond["coupon_freq"]
    months    = 12 // freq
    period_days = 365.25 / freq
    d = bond["maturity"]
    import calendar
    while d > settlement:
        m, y = d.month - months, d.year
        while m <= 0:
            m += 12
            y -= 1
        last = calendar.monthrange(y, m)[1]
        d = d.replace(year=y, month=m, day=min(d.day, last))
    days_accrued = (settlement - d).days
    return round((bond["coupon"] / freq) * (days_accrued / period_days), 6)


def clean_price_from_ytm(bond, settlement, ytm_pct):
    return round(dirty_price(bond, settlement, ytm_pct) - accrued_interest(bond, settlement), 6)


def ytm_from_clean_price(bond: dict, settlement: datetime.date, cp: float,
                          tol=1e-8, max_iter=300) -> float:
    """Newton-Raphson : trouve le YTM depuis le clean price"""
    ai    = accrued_interest(bond, settlement)
    dirty = cp + ai
    y     = bond["coupon"]          # initialisation proche du coupon

    for _ in range(max_iter):
        p  = dirty_price(bond, settlement, y)
        p2 = dirty_price(bond, settlement, y + 0.001)
        d  = (p2 - p) / 0.001
        if abs(d) < 1e-14:
            break
        delta = (p - dirty) / d
        y    -= delta
        if abs(delta) < tol:
            break
    return round(y, 8)


def modified_duration(bond: dict, settlement: datetime.date, ytm_pct: float) -> float:
    """Modified duration = Macaulay / (1 + y/freq)."""
    freq  = bond["coupon_freq"]
    r     = ytm_pct / 100.0
    dp    = dirty_price(bond, settlement, ytm_pct)
    cfs   = cashflows(bond, settlement)

    mac = sum(
        years_between(settlement, dt) * cf / ((1 + r) ** years_between(settlement, dt))
        for dt, cf in cfs
    ) / dp

    return round(mac / (1 + r / freq), 6)


def convexity(bond: dict, settlement: datetime.date, ytm_pct: float) -> float:
    """Convexite = Derive 2 du prix par rapport au yield"""
    r   = ytm_pct / 100.0
    dp  = dirty_price(bond, settlement, ytm_pct)
    cfs = cashflows(bond, settlement)

    conv = sum(
        years_between(settlement, dt) * (years_between(settlement, dt) + 1)
        * cf / ((1 + r) ** years_between(settlement, dt))
        for dt, cf in cfs
    ) / (dp * (1 + r) ** 2)

    return round(conv, 6)


def dv01(bond: dict, settlement: datetime.date, ytm_pct: float) -> float:
    """DV01 = variation du dirty price pour 1bp de hausse de yiel"""
    p_up   = dirty_price(bond, settlement, ytm_pct + 0.01)
    p_down = dirty_price(bond, settlement, ytm_pct - 0.01)
    return round((p_down - p_up) / 2.0, 6)


def compute_ytw(bond: dict, settlement: datetime.date, cp: float) -> dict:
    """
    Yield-to-Worst = min(YTM, YTC pour chaque date de call)
    """
    ytm = ytm_from_clean_price(bond, settlement, cp)
    best = {"yield": ytm, "date": bond["maturity"], "label": "YTM"}

    for call_date, call_px in bond["call_schedule"]:
        if call_date <= settlement:
            continue

        # Flux tronqués  call_date
        cfs = [(dt, cf) for dt, cf in cashflows(bond, settlement) if dt <= call_date]
        if not cfs:
            continue

        # Dernier flux = call_price + coupon 
        last_dt, last_cf = cfs[-1]
        cpn_period = bond["coupon"] / bond["coupon_freq"]
        # retirer le principal (face) et mettre call_px
        if last_dt == bond["maturity"]:
            cfs[-1] = (last_dt, last_cf - bond["face"] + call_px)
        else:
            cfs[-1] = (last_dt, cpn_period + call_px)

        # Newton-Raphson sur flux tronqués
        ai    = accrued_interest(bond, settlement)
        dirty = cp + ai
        y     = bond["coupon"]

        for _ in range(200):
            p  = sum(cf / ((1 + y/100) ** years_between(settlement, dt)) for dt, cf in cfs)
            p2 = sum(cf / ((1 + (y+0.001)/100) ** years_between(settlement, dt)) for dt, cf in cfs)
            d  = (p2 - p) / 0.001
            if abs(d) < 1e-14:
                break
            delta = (p - dirty) / d
            y    -= delta
            if abs(delta) < 1e-8:
                break

        ytc = round(y, 6)
        if ytc < best["yield"]:
            best = {"yield": ytc, "date": call_date, "label": f"YTC {call_date.strftime('%b %Y')}"}

    return best


# TOTAL


def total_return(bond: dict, market: dict, horizon_months: int,
                 d_spread_bps: float, d_rate_bps: float) -> dict:
    """
    total return sur un horizon donné pour une variation
    de spread (d_spread_bps) et de taux risk-free (d_rate_bps)

    Formule :
      TR = Carry + Roll-down - ModDur x delta Yield + 1/2 Conv x deltaYield^^2

     deltaYield = d_rate_bps/10000 + d_spread_bps/10000
    """
    s0      = market["settlement_date"]
    cp      = market["clean_price"]
    ytm0    = ytm_from_clean_price(bond, s0, cp)
    mod_dur = modified_duration(bond, s0, ytm0)
    conv    = convexity(bond, s0, ytm0)
    ai0     = accrued_interest(bond, s0)

    # Carry : coupon accumul sur l'horizon 
    carry_pct = bond["coupon"] * (horizon_months / 12.0)

    # On estime  bond HY BB-  ~8bps/an de roll-down
    roll_pct = mod_dur * 0.08 * (horizon_months / 12.0)

    #  Effet taux + spread (approximation 2nd ordre)
    d_yield_total = (d_rate_bps + d_spread_bps) / 10000.0
    price_effect_pct = (-mod_dur * d_yield_total + 0.5 * conv * d_yield_total ** 2) * 100

    #  Prix de sortie 
    horizon_date = s0 + datetime.timedelta(days=horizon_months * 30)
    ytm_exit     = ytm0 + (d_rate_bps + d_spread_bps) / 100.0
    cp_exit      = clean_price_from_ytm(bond, horizon_date, max(0.1, ytm_exit))

    total_pct = carry_pct + roll_pct + price_effect_pct

    return {
        "carry_pct":        round(carry_pct, 4),
        "roll_pct":         round(roll_pct, 4),
        "price_effect_pct": round(price_effect_pct, 4),
        "total_pct":        round(total_pct, 4),
        "price_entry":      cp,
        "price_exit":       round(cp_exit, 4),
        "ytm_entry":        round(ytm0, 4),
        "ytm_exit":         round(ytm_exit, 4),
        "mod_dur":          mod_dur,
        "convexity":        conv,
    }


def break_even_spread(bond: dict, market: dict,
                      horizon_months: int, d_rate_bps: float = 0.0) -> float:
    """
    Dichotomie : spread widening maximum pour TR >= 0.
    """
    lo, hi = -500.0, 3000.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        tr  = total_return(bond, market, horizon_months, mid, d_rate_bps)
        if tr["total_pct"] > 0:
            lo = mid
        else:
            hi = mid
    return round((lo + hi) / 2.0, 1)


def tr_matrix(bond: dict, market: dict, horizon: int = 12) -> dict:
    """Matrice  combinaison Taux  Spread"""
    rate_steps   = [-50, -25, 0, +25, +50, +75, +100]
    spread_steps = [-100, -60, -30, 0, +30, +60, +100, +150, +200]
    matrix = {}
    for dr in rate_steps:
        matrix[dr] = {}
        for ds in spread_steps:
            tr = total_return(bond, market, horizon, ds, dr)
            matrix[dr][ds] = round(tr["total_pct"], 2)
    return matrix, rate_steps, spread_steps

# SCENARIOS 

def build_scenarios(issuer: str) -> dict:
    """Scénarios"""
    base_scenarios = {
        "fav":  {"label": " Fav",  "d_spread": -60,  "d_rate": -25, "prob": 25},
        "base":  {"label": " Base",  "d_spread":   0,  "d_rate":   0, "prob": 50},
        "def":  {"label": " Def",  "d_spread": +120, "d_rate": +25, "prob": 20},
        "tail":  {"label": " Tail",  "d_spread": +300, "d_rate": +50, "prob":  5},
    }

    narratives = {
        "Loxam SAS": {
            "fav": "Deleveraging accéléré vers 3.8x. Rebond BTP France (élections municipales 2026). BCE baisse 2x25bps. Compression spread vers env 260bps.",
            "base": "Levier stable ~4.1x. FCF positif. Taux et spreads stables. TR dominé par le carry 6.4%.",
            "def": "BTP européen -10%, FCF réduit. Spreads élargissent vers 440bps. Prix <97. TR négatif mais pas de défaut.",
            "tail": "Choc macro sévère. Levier >5.5x, approche seuil covenant RCF. Spreads >600bps, prix <90.",
        },
        "Picard Bondco SA": {
            "fav": "Consommateur résilient, pricing power maintenu. Désendettement accéléré. Spreads vers ~280bps.",
            "base": "Levier stable ~5.1x. Marché surgelés défensif. Portage 5.4% satisfaisant en environnement stable.",
            "def": "Pression sur le pouvoir d'achat. EBITDA sous pression. Spreads vers 500bps, prix <97.",
            "tail": "Choc consommateur + refinancement difficile. Levier >6x. Risque de restructuration.",
        },
    }

    # Fallback générique
    generic_narrative = {
        "fav": "Amélioration du profil crédit, compression des spreads.",
        "base": "Situation stable, TR dominé par le carry.",
        "def": "Détérioration macro, élargissement des spreads.",
        "tail": "Choc sévère, stress de liquidité.",
    }

    narr = narratives.get(issuer, generic_narrative)
    for key in base_scenarios:
        base_scenarios[key]["narrative"] = narr.get(key, generic_narrative[key])

    return base_scenarios


# INTERFACE 


def prompt(label: str, default, cast=str):
    """Demande une valeur """
    val = input(f"  {label} [{default}] : ").strip()
    return cast(val) if val else cast(default) if not isinstance(default, str) else default


def interactive_input() -> dict:
    print("\n" + "═" * 60)
    print("  Analyse Oblig - Saisie des paramètres")
    print("═" * 60)
    print("\n  Appuyez sur Entrée pour garder la valeur par défaut (Loxam)\n")

    bond = {
        "name":     prompt("Nom de l'obligation", "Loxam SAS SSN 6.375% Oct 2029"),
        "issuer":   prompt("Émetteur", "Loxam SAS"),
        "isin":     prompt("ISIN", "XS2558627953"),
        "coupon":   prompt("Coupon (%)", 6.375, float),
        "coupon_freq": prompt("Fréquence coupon (1=annuel, 2=semi-annuel)", 2, int),
        "face":     100.0,
        "maturity": datetime.date.fromisoformat(
            prompt("Maturité (YYYY-MM-DD)", "2029-10-15")
        ),
        "call_schedule": [
            (datetime.date(2026, 10, 15), 103.188),
            (datetime.date(2027, 10, 15), 101.594),
            (datetime.date(2028, 10, 15), 100.000),
        ],
        "seniority":    prompt("Séniorité", "Senior Secured"),
        "rating_sp":    prompt("Rating S&P", "BB-"),
        "rating_moodys": prompt("Rating Moody's", "B1"),
        "sector":       prompt("Secteur", "Equipment Rental"),
        "currency":     "EUR",
        "notional_mEUR": prompt("Notionnel (€M)", 600, float),
    }

    print()
    market = {
        "clean_price":    prompt("Prix clean actuel", 101.50, float),
        "oas_bps":        prompt("OAS actuel (bps)", 320, float),
        "rf_rate":        prompt("Taux risk-free EUR 5Y (%)", 2.45, float),
        "settlement_date": datetime.date.fromisoformat(
            prompt("Date de settlement (YYYY-MM-DD)", str(datetime.date.today() + datetime.timedelta(days=2)))
        ),
    }

    print()
    credit = {
        "net_leverage": prompt("Levier net (x)", 4.3, float),
        "icr":          prompt("ICR (x)", 4.1, float),
        "fcf_mEUR":     prompt("FCF (€M)", 310, float),
        "ebitda_mEUR":  prompt("EBITDA (€M)", 953, float),
        "net_debt_mEUR": prompt("Dette nette (€M)", 4095, float),
        "outlook":      prompt("Outlook crédit", "Stable / Positif"),
    }

    print()
    horizon = prompt("Horizon d'analyse (mois)", 12, int)

    return {"bond": bond, "market": market, "credit": credit, "horizon": horizon}


# MOTEUR D'ANALYSE 
def run_full_analysis(bond: dict, market: dict, credit: dict, horizon: int = 12) -> dict:
    """Pipeline principal"""
    settlement = market["settlement_date"]
    cp         = market["clean_price"]

    ai       = accrued_interest(bond, settlement)
    dp       = cp + ai
    ytm      = ytm_from_clean_price(bond, settlement, cp)
    ytw_info = compute_ytw(bond, settlement, cp)
    mod_dur  = modified_duration(bond, settlement, ytm)
    conv     = convexity(bond, settlement, ytm)
    dv01_val = dv01(bond, settlement, ytm)
    spread   = market["oas_bps"]
    rf       = market["rf_rate"]

    scenarios = build_scenarios(bond["issuer"])
    scenario_results = {}
    for key, s in scenarios.items():
        tr = total_return(bond, market, horizon, s["d_spread"], s["d_rate"])
        scenario_results[key] = {**s, **tr}

    etr = round(sum(
        v["prob"] / 100.0 * v["total_pct"]
        for v in scenario_results.values()
    ), 4)

    base_decomp = total_return(bond, market, horizon, 0, 0)

    #  Matrice TR 
    matrix, rate_steps, spread_steps = tr_matrix(bond, market, horizon)

    #  Break-even 
    be_0    = break_even_spread(bond, market, horizon, 0.0)
    be_50   = break_even_spread(bond, market, horizon, 50.0)
    be_100  = break_even_spread(bond, market, horizon, 100.0)

    #  Score 
    lev   = credit.get("net_leverage", 5.0)
    icr   = credit.get("icr", 3.0)
    fcf   = credit.get("fcf_mEUR", 0)
    ebitda = credit.get("ebitda_mEUR", 1)

    s_lev  = max(0, min(30, 30 * (6 - lev) / 3))
    s_icr  = max(0, min(20, 20 * icr / 4))
    s_fcf  = max(0, min(20, 20 * (fcf / ebitda) / 0.3)) if ebitda > 0 else 0
    s_liq  = 12
    s_esg  = 9
    score_total = round(s_lev + s_icr + s_fcf + s_liq + s_esg, 1)

    return {
        "bond":            bond,
        "market":          market,
        "credit":          credit,
        "settlement":      settlement,
        "horizon":         horizon,
        "clean_price":     cp,
        "dirty_price":     round(dp, 4),
        "accrued":         round(ai, 4),
        "ytm":             round(ytm, 4),
        "ytw":             ytw_info,
        "mod_dur":         mod_dur,
        "convexity":       conv,
        "dv01":            dv01_val,
        "spread_bps":      spread,
        "rf_rate":         rf,
        "scenarios":       scenario_results,
        "etr":             etr,
        "base_decomp":     base_decomp,
        "matrix":          matrix,
        "rate_steps":      rate_steps,
        "spread_steps":    spread_steps,
        "be_0":            be_0,
        "be_50":           be_50,
        "be_100":          be_100,
        "score":           score_total,
        "score_components": {
            "levier": round(s_lev, 1),
            "couverture": round(s_icr, 1),
            "fcf": round(s_fcf, 1),
            "liquidite": s_liq,
            "esg": s_esg,
        },
        "date": datetime.date.today().strftime("%d %B %Y"),
    }

# RENDU HTML 

def render_report(res: dict, output_path: str):
    """   HTML  complet"""
    bond     = res["bond"]
    base     = res["base_decomp"]
    ytw_info = res["ytw"]
    matrix   = res["matrix"]
    rate_steps   = res["rate_steps"]
    spread_steps = res["spread_steps"]
    scen     = res["scenarios"]
    credit   = res["credit"]
    score    = res["score"]
    sc_comp  = res["score_components"]

    #Chart.js 
    scenario_labels = [s["label"] for s in scen.values()]
    scenario_trs    = [round(s["total_pct"], 2) for s in scen.values()]
    scenario_probs  = [s["prob"] for s in scen.values()]
    scenario_colors = ["#22c55e", "#3b82f6", "#f59e0b", "#ef4444"]

    decomp_labels = ["Carry", "Roll-down", "Effet taux/spread"]
    decomp_vals   = [
        round(base["carry_pct"], 2),
        round(base["roll_pct"], 2),
        round(base["price_effect_pct"], 2),
    ]
    decomp_colors = ["#22c55e", "#3b82f6", "#f59e0b" if base["price_effect_pct"] >= 0 else "#ef4444"]

    # Matrice en JSON
    matrix_json = json.dumps({
        "rows": rate_steps,
        "cols": spread_steps,
        "data": [[matrix[r][s] for s in spread_steps] for r in rate_steps],
    })

    # Score gauge data
    score_labels = list(sc_comp.keys())
    score_vals   = list(sc_comp.values())
    score_maxs   = [30, 20, 20, 15, 15]

    # Call schedule
    call_rows_html = ""
    for call_date, call_px in bond["call_schedule"]:
        dist = years_between(res["settlement"], call_date)
        call_rows_html += f"""
        <tr>
          <td>{call_date.strftime('%d %b %Y')}</td>
          <td>{call_px:.3f}</td>
          <td>{dist:.2f}y</td>
          <td style="color:{'#22c55e' if call_px <= res['clean_price'] else '#f59e0b'}">
            {'Callable à prime' if call_px > 100 else 'At par'}
          </td>
        </tr>"""

    scenario_cards_html = ""
    card_styles = [
        ("border-left:3px solid #22c55e; background:#f0fdf4;", "#16a34a"),
        ("border-left:3px solid #3b82f6; background:#eff6ff;", "#1d4ed8"),
        ("border-left:3px solid #f59e0b; background:#fffbeb;", "#d97706"),
        ("border-left:3px solid #ef4444; background:#fef2f2;", "#dc2626"),
    ]
    for (key, s), (card_style, color) in zip(scen.items(), card_styles):
        tr_sign = "+" if s["total_pct"] >= 0 else ""
        scenario_cards_html += f"""
        <div class="scenario-card" style="{card_style}">
          <div class="sc-header">
            <span class="sc-label">{s['label']}</span>
            <span class="sc-tr" style="color:{color};">{tr_sign}{s['total_pct']:.2f}%</span>
          </div>
          <div class="sc-meta">
            delta Spread: {'+' if s['d_spread'] >= 0 else ''}{s['d_spread']}bps &nbsp;|&nbsp;
            delta Taux: {'+' if s['d_rate'] >= 0 else ''}{s['d_rate']}bps &nbsp;|&nbsp;
            Proba: {s['prob']}% &nbsp;|&nbsp;
            Prix sortie: {s['price_exit']:.2f}
          </div>
          <div class="sc-narrative">{s['narrative']}</div>
        </div>"""

    #  HTML 
    html = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{bond['name']} - Rapport d'Investissement</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
@import url('https://fonts.googleapis.com/css2?family=Geist+Mono:wght@400;500;600&family=Geist:wght@300;400;500;600&display=swap');

:root {{
  --bg:       #0f1117;
  --surface:  #161b27;
  --surface2: #1e2535;
  --border:   rgba(255,255,255,0.07);
  --border2:  rgba(255,255,255,0.13);
  --text:     #e2e8f4;
  --muted:    #64748b;
  --accent:   #3b82f6;
  --green:    #22c55e;
  --amber:    #f59e0b;
  --red:      #ef4444;
  --mono:     'Geist Mono', monospace;
  --sans:     'Geist', sans-serif;
}}

* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html {{ scroll-behavior: smooth; }}
body {{
  font-family: var(--sans);
  background: var(--bg);
  color: var(--text);
  font-size: 13px;
  line-height: 1.6;
}}

/* ── Layout ─────────────────────────────────── */
.layout {{ display: flex; min-height: 100vh; }}

/* ── Sidebar ─────────────────────────────────── */
.sidebar {{
  width: 220px;
  flex-shrink: 0;
  background: var(--surface);
  border-right: 1px solid var(--border);
  padding: 24px 0;
  position: sticky;
  top: 0;
  height: 100vh;
  overflow-y: auto;
}}
.sidebar-logo {{
  padding: 0 20px 20px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 16px;
}}
.sidebar-logo .logo-text {{
  font-family: var(--mono);
  font-size: 11px;
  color: var(--accent);
  letter-spacing: 0.12em;
  text-transform: uppercase;
}}
.sidebar-logo .logo-issuer {{
  font-size: 13px;
  font-weight: 600;
  color: var(--text);
  margin-top: 4px;
  line-height: 1.3;
}}
.nav-group {{ padding: 0 12px; margin-bottom: 4px; }}
.nav-label {{
  font-family: var(--mono);
  font-size: 9px;
  color: var(--muted);
  letter-spacing: 0.12em;
  text-transform: uppercase;
  padding: 10px 8px 4px;
}}
.nav-item {{
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 7px 8px;
  border-radius: 6px;
  cursor: pointer;
  font-size: 12px;
  color: var(--muted);
  text-decoration: none;
  transition: all 0.15s;
  border: 1px solid transparent;
}}
.nav-item:hover {{ color: var(--text); background: var(--surface2); }}
.nav-item.active {{ color: var(--text); background: var(--surface2); border-color: var(--border2); }}
.nav-dot {{ width: 5px; height: 5px; border-radius: 50%; flex-shrink: 0; }}

/* ── Main ────────────────────────────────────── */
.main {{ flex: 1; overflow-x: hidden; }}

/* ── Top header ──────────────────────────────── */
.top-header {{
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  padding: 20px 32px;
  position: sticky;
  top: 0;
  z-index: 10;
}}
.top-header h1 {{
  font-size: 15px;
  font-weight: 600;
  color: var(--text);
}}
.top-header .meta {{
  font-family: var(--mono);
  font-size: 10px;
  color: var(--muted);
  margin-top: 3px;
  letter-spacing: 0.05em;
}}

/* ── KPI strip ───────────────────────────────── */
.kpi-strip {{
  display: grid;
  grid-template-columns: repeat(7, 1fr);
  border-bottom: 1px solid var(--border);
  background: var(--surface);
}}
.kpi-item {{
  padding: 14px 16px;
  border-right: 1px solid var(--border);
}}
.kpi-item:last-child {{ border-right: none; }}
.kpi-l {{
  font-family: var(--mono);
  font-size: 9px;
  color: var(--muted);
  letter-spacing: 0.1em;
  text-transform: uppercase;
}}
.kpi-v {{
  font-family: var(--mono);
  font-size: 18px;
  font-weight: 600;
  color: var(--text);
  margin-top: 3px;
}}
.kpi-s {{ font-size: 10px; color: var(--muted); margin-top: 1px; }}

/* ── Content ─────────────────────────────────── */
.content {{ padding: 28px 32px; }}
.section {{ margin-bottom: 40px; scroll-margin-top: 80px; }}
.section-header {{
  display: flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 18px;
  padding-bottom: 10px;
  border-bottom: 1px solid var(--border);
}}
.sec-num {{
  font-family: var(--mono);
  font-size: 10px;
  color: var(--muted);
  letter-spacing: 0.08em;
}}
.sec-title {{
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: var(--text);
}}

/* ── Cards ───────────────────────────────────── */
.card {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px 18px;
}}
.card-label {{
  font-family: var(--mono);
  font-size: 9px;
  color: var(--muted);
  letter-spacing: 0.1em;
  text-transform: uppercase;
}}
.card-value {{
  font-family: var(--mono);
  font-size: 24px;
  font-weight: 600;
  color: var(--text);
  margin-top: 4px;
}}
.card-sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}

/* ── Grids ───────────────────────────────────── */
.grid-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }}
.grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }}
.grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
.grid-2-1 {{ display: grid; grid-template-columns: 2fr 1fr; gap: 16px; }}

/* ── Tables ──────────────────────────────────── */
.table-wrap {{ overflow-x: auto; }}
table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
th {{
  text-align: left;
  padding: 7px 10px;
  background: var(--surface2);
  color: var(--muted);
  font-family: var(--mono);
  font-size: 10px;
  letter-spacing: 0.05em;
  border-bottom: 1px solid var(--border);
  font-weight: 500;
}}
td {{
  padding: 8px 10px;
  border-bottom: 1px solid var(--border);
  color: var(--text);
}}
tr:last-child td {{ border-bottom: none; }}
.num {{ font-family: var(--mono); text-align: right; }}

/* ── Charts ──────────────────────────────────── */
.chart-box {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px;
}}
.chart-title {{
  font-size: 11px;
  font-weight: 600;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.05em;
  margin-bottom: 14px;
}}

/* ── Matrix ──────────────────────────────────── */
.matrix-table th {{ text-align: center; min-width: 56px; }}
.matrix-table td {{
  text-align: center;
  min-width: 56px;
  font-family: var(--mono);
  font-size: 11px;
  font-weight: 500;
  padding: 6px 4px;
}}

/* ── Scenarios ───────────────────────────────── */
.scenario-card {{
  border-radius: 8px;
  padding: 14px 16px;
  margin-bottom: 10px;
}}
.sc-header {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 5px;
}}
.sc-label {{ font-weight: 600; font-size: 13px; color: #1e293b; }}
.sc-tr {{ font-family: var(--mono); font-size: 16px; font-weight: 600; }}
.sc-meta {{ font-family: var(--mono); font-size: 11px; color: #475569; margin-bottom: 6px; }}
.sc-narrative {{ font-size: 12px; color: #374151; line-height: 1.5; }}

/* ── ETR box ─────────────────────────────────── */
.etr-box {{
  background: linear-gradient(135deg, #1e3a5f 0%, #1e293b 100%);
  border: 1px solid #3b82f6;
  border-radius: 10px;
  padding: 20px 24px;
  display: flex;
  align-items: center;
  gap: 24px;
  margin-bottom: 16px;
}}
.etr-main {{ flex: 1; }}
.etr-val {{ font-family: var(--mono); font-size: 36px; font-weight: 600; color: #60a5fa; }}
.etr-label {{ font-size: 13px; color: #94a3b8; margin-top: 3px; }}
.etr-formula {{
  font-family: var(--mono);
  font-size: 11px;
  color: #64748b;
  line-height: 1.8;
  border-left: 1px solid #3b82f6;
  padding-left: 16px;
}}

/* ── Score bars ──────────────────────────────── */
.score-item {{ display: flex; align-items: center; gap: 10px; margin-bottom: 8px; }}
.score-label {{ font-size: 11px; color: var(--muted); min-width: 90px; }}
.score-track {{ flex: 1; height: 6px; background: var(--surface2); border-radius: 3px; overflow: hidden; }}
.score-fill {{ height: 6px; border-radius: 3px; background: var(--accent); transition: width 0.8s ease; }}
.score-val {{ font-family: var(--mono); font-size: 11px; color: var(--text); min-width: 50px; text-align: right; }}

/* ── Break-even ──────────────────────────────── */
.be-cards {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }}
.be-card {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px;
}}
.be-card .be-val {{
  font-family: var(--mono);
  font-size: 22px;
  font-weight: 600;
  color: var(--red);
  margin-top: 4px;
}}
.be-card .be-sub {{ font-size: 11px; color: var(--muted); margin-top: 3px; line-height: 1.4; }}

/* ── Credit badges ───────────────────────────── */
.badge {{
  display: inline-block;
  padding: 3px 8px;
  border-radius: 4px;
  font-family: var(--mono);
  font-size: 10px;
  font-weight: 600;
  letter-spacing: 0.04em;
}}
.badge-bb  {{ background: rgba(34,197,94,0.15);  color: #22c55e; }}
.badge-b   {{ background: rgba(245,158,11,0.15); color: #f59e0b; }}
.badge-ccc {{ background: rgba(239,68,68,0.15);  color: #ef4444; }}

/* ── Footer ──────────────────────────────────── */
.footer {{
  margin-top: 40px;
  padding: 16px 32px;
  border-top: 1px solid var(--border);
  font-family: var(--mono);
  font-size: 10px;
  color: var(--muted);
  display: flex;
  justify-content: space-between;
}}

/* ── Animations ──────────────────────────────── */
@keyframes fadeUp {{
  from {{ opacity: 0; transform: translateY(12px); }}
  to   {{ opacity: 1; transform: translateY(0); }}
}}
.section {{ animation: fadeUp 0.4s ease both; }}
.section:nth-child(2) {{ animation-delay: 0.05s; }}
.section:nth-child(3) {{ animation-delay: 0.10s; }}
.section:nth-child(4) {{ animation-delay: 0.15s; }}
.section:nth-child(5) {{ animation-delay: 0.20s; }}
.section:nth-child(6) {{ animation-delay: 0.25s; }}
.section:nth-child(7) {{ animation-delay: 0.30s; }}

@media (max-width: 900px) {{
  .sidebar {{ display: none; }}
  .kpi-strip {{ grid-template-columns: repeat(3, 1fr); }}
  .grid-4, .grid-3 {{ grid-template-columns: 1fr 1fr; }}
  .grid-2, .grid-2-1 {{ grid-template-columns: 1fr; }}
  .be-cards {{ grid-template-columns: 1fr; }}
}}
</style>
</head>
<body>

<div class="layout">

<!-- ── SIDEBAR ─────────────────────────────────────────────── -->
<nav class="sidebar">
  <div class="sidebar-logo">
    <div class="logo-text">Bond Analyzer</div>
    <div class="logo-issuer">{bond['name']}</div>
  </div>
  <div class="nav-group">
    <div class="nav-label">Pricing</div>
    <a class="nav-item active" href="#metrics">
      <span class="nav-dot" style="background:#3b82f6;"></span> Métriques
    </a>
    <a class="nav-item" href="#callschedule">
      <span class="nav-dot" style="background:#8b5cf6;"></span> Call schedule
    </a>
  </div>
  <div class="nav-group">
    <div class="nav-label">Projections</div>
    <a class="nav-item" href="#totalreturn">
      <span class="nav-dot" style="background:#22c55e;"></span> Total Return
    </a>
    <a class="nav-item" href="#scenarios">
      <span class="nav-dot" style="background:#f59e0b;"></span> Scénarios
    </a>
    <a class="nav-item" href="#matrix">
      <span class="nav-dot" style="background:#06b6d4;"></span> Matrice TR
    </a>
    <a class="nav-item" href="#breakeven">
      <span class="nav-dot" style="background:#ef4444;"></span> Break-even
    </a>
  </div>
  <div class="nav-group">
    <div class="nav-label">Crédit</div>
    <a class="nav-item" href="#credit">
      <span class="nav-dot" style="background:#f97316;"></span> Score crédit
    </a>
  </div>
</nav>

<!-- ── MAIN ─────────────────────────────────────────────────── -->
<div class="main">

  <!-- Top header -->
  <div class="top-header">
    <h1>{bond['name']}</h1>
    <div class="meta">
      ISIN : {bond.get('isin','-')} &nbsp;·&nbsp;
      {bond['seniority']} &nbsp;·&nbsp;
      S&P : {bond['rating_sp']} / Moody's : {bond['rating_moodys']} &nbsp;·&nbsp;
      Secteur : {bond['sector']} &nbsp;·&nbsp;
      Valorisation au {res['date']}
    </div>
  </div>

  <!-- KPI Strip -->
  <div class="kpi-strip">
    <div class="kpi-item">
      <div class="kpi-l">Clean Price</div>
      <div class="kpi-v">{res['clean_price']:.2f}</div>
      <div class="kpi-s">Dirty: {res['dirty_price']:.2f}</div>
    </div>
    <div class="kpi-item">
      <div class="kpi-l">YTM</div>
      <div class="kpi-v" style="color:#60a5fa;">{res['ytm']:.2f}%</div>
      <div class="kpi-s">Yield to maturity</div>
    </div>
    <div class="kpi-item">
      <div class="kpi-l">YTW</div>
      <div class="kpi-v" style="color:#a78bfa;">{ytw_info['yield']:.2f}%</div>
      <div class="kpi-s">{ytw_info['label']}</div>
    </div>
    <div class="kpi-item">
      <div class="kpi-l">OAS</div>
      <div class="kpi-v">{res['spread_bps']:.0f}bps</div>
      <div class="kpi-s">RF: {res['rf_rate']:.2f}%</div>
    </div>
    <div class="kpi-item">
      <div class="kpi-l">Mod. Duration</div>
      <div class="kpi-v">{res['mod_dur']:.2f}</div>
      <div class="kpi-s">années</div>
    </div>
    <div class="kpi-item">
      <div class="kpi-l">DV01</div>
      <div class="kpi-v">{res['dv01']:.4f}</div>
      <div class="kpi-s">€ / €100 nominal</div>
    </div>
    <div class="kpi-item">
      <div class="kpi-l">Expected TR</div>
      <div class="kpi-v" style="color:#22c55e;">+{res['etr']:.2f}%</div>
      <div class="kpi-s">sur {res['horizon']} mois</div>
    </div>
  </div>

  <!-- ── CONTENT ─────────────────────────────────────────────── -->
  <div class="content">

    <!-- 1. MÉTRIQUES OBLIGATAIRES -->
    <div class="section" id="metrics">
      <div class="section-header">
        <span class="sec-num">01</span>
        <span class="sec-title">Métriques Obligataires</span>
      </div>
      <div class="grid-4" style="margin-bottom:16px;">
        <div class="card">
          <div class="card-label">Coupon annuel</div>
          <div class="card-value" style="color:#22c55e;">{bond['coupon']:.3f}%</div>
          <div class="card-sub">{'Semestriel' if bond['coupon_freq'] == 2 else 'Annuel'}</div>
        </div>
        <div class="card">
          <div class="card-label">Accrued Interest</div>
          <div class="card-value">{res['accrued']:.4f}</div>
          <div class="card-sub">Au {res['date']}</div>
        </div>
        <div class="card">
          <div class="card-label">Échéance résiduelle</div>
          <div class="card-value">{years_between(res['settlement'], bond['maturity']):.2f}y</div>
          <div class="card-sub">{bond['maturity'].strftime('%d %b %Y')}</div>
        </div>
        <div class="card">
          <div class="card-label">Convexité</div>
          <div class="card-value">{res['convexity']:.3f}</div>
          <div class="card-sub">2ème ordre</div>
        </div>
      </div>

      <!-- Mini table métriques avancées -->
      <div class="card">
        <table>
          <tr>
            <th>Métrique</th><th>Valeur</th><th>Interprétation</th>
          </tr>
          <tr>
            <td>Modified Duration</td>
            <td class="num" style="color:#60a5fa;">{res['mod_dur']:.4f} ans</td>
            <td style="color:var(--muted);">Pour +100bps de yield -> prix −{res['mod_dur']:.2f}%</td>
          </tr>
          <tr>
            <td>DV01 (Dollar Value 1bp)</td>
            <td class="num" style="color:#60a5fa;">{res['dv01']:.5f} €</td>
            <td style="color:var(--muted);">Perte/gain par 1bp de mouvement de yield (pour €100 nominal)</td>
          </tr>
          <tr>
            <td>Convexité</td>
            <td class="num" style="color:#a78bfa;">{res['convexity']:.4f}</td>
            <td style="color:var(--muted);">Effet 2nd ordre - favorable pour l'investisseur long</td>
          </tr>
          <tr>
            <td>Spread vs RF</td>
            <td class="num" style="color:#22c55e;">{res['spread_bps']:.0f} bps</td>
            <td style="color:var(--muted);">Prime de risque crédit + liquidité au-dessus du swap EUR</td>
          </tr>
          <tr>
            <td>YTM − YTW</td>
            <td class="num" style="color:#f59e0b;">{round(res['ytm'] - ytw_info['yield'], 4):.4f}%</td>
            <td style="color:var(--muted);">Coût de l'optionalité call pour l'investisseur</td>
          </tr>
        </table>
      </div>
    </div>

    <!-- 2. CALL SCHEDULE & YTW -->
    <div class="section" id="callschedule">
      <div class="section-header">
        <span class="sec-num">02</span>
        <span class="sec-title">Call Schedule & Yield-to-Worst</span>
      </div>
      <div class="grid-2">
        <div class="card">
          <table>
            <tr><th>Date de call</th><th>Prix</th><th>Distance</th><th>Type</th></tr>
            {call_rows_html}
            <tr style="border-top:1px solid var(--border2);">
              <td style="font-weight:600;">Maturité (YTM)</td>
              <td class="num">{bond['face']:.3f}</td>
              <td class="num">{years_between(res['settlement'], bond['maturity']):.2f}y</td>
              <td>Remboursement</td>
            </tr>
          </table>
        </div>
        <div class="card" style="display:flex;flex-direction:column;justify-content:center;">
          <div class="card-label">Yield-to-Worst (YTW)</div>
          <div style="font-family:var(--mono);font-size:36px;font-weight:600;color:#a78bfa;margin:8px 0;">
            {ytw_info['yield']:.3f}%
          </div>
          <div style="font-size:12px;color:var(--muted);margin-bottom:12px;">
            Pire rendement possible → via <strong style="color:var(--text);">{ytw_info['label']}</strong>
          </div>
          <div style="background:var(--surface2);border-radius:6px;padding:12px;font-size:12px;color:#94a3b8;line-height:1.6;">
            Le YTW est le rendement minimum garanti. En HY, 
            l'émetteur a intérêt à rappeler le bond si les spreads 
            se compriment (refinancement moins cher). L'investisseur 
            doit donc utiliser le YTW comme référence de rendement.
          </div>
        </div>
      </div>
    </div>


    <!-- 3. TOTAL RETURN DÉCOMPOSITION -->
    <div class="section" id="totalreturn">
      <div class="section-header">
        <span class="sec-num">03</span>
        <span class="sec-title">Décomposition du Total Return - Scénario Base ({res['horizon']} mois)</span>
      </div>
      <div class="grid-2">
        <div class="chart-box">
          <div class="chart-title">Contributions au TR (scénario base : delta spread = 0, delta taux = 0)</div>
          <canvas id="decompChart" height="200"></canvas>
        </div>
        <div class="card">
          <div style="font-family:var(--mono);font-size:10px;color:var(--muted);text-transform:uppercase;letter-spacing:0.08em;margin-bottom:12px;">Formule TR (approx. 2nd ordre)</div>
          <div style="font-family:var(--mono);font-size:12px;color:#60a5fa;line-height:2.2;background:var(--surface2);border-radius:6px;padding:14px;">
            TR ≈ <span style="color:#22c55e;">Carry</span><br>
            &nbsp;&nbsp;&nbsp;+ <span style="color:#3b82f6;">Roll-down</span><br>
            &nbsp;&nbsp;&nbsp;- <span style="color:#f59e0b;">ModDur</span> x <span style="color:#f59e0b;">delta Yield</span><br>
            &nbsp;&nbsp;&nbsp;+ <span style="color:#a78bfa;">1/2 x Convexité</span> x <span style="color:#a78bfa;">delta Yield²</span>
          </div>
          <div style="margin-top:16px;">
            <div class="score-item">
              <span class="score-label">Carry</span>
              <div class="score-track"><div class="score-fill" style="width:{min(100, abs(base['carry_pct'])/8*100):.0f}%;background:#22c55e;"></div></div>
              <span class="score-val" style="color:#22c55e;">+{base['carry_pct']:.3f}%</span>
            </div>
            <div class="score-item">
              <span class="score-label">Roll-down</span>
              <div class="score-track"><div class="score-fill" style="width:{min(100, abs(base['roll_pct'])/8*100):.0f}%;background:#3b82f6;"></div></div>
              <span class="score-val" style="color:#3b82f6;">+{base['roll_pct']:.3f}%</span>
            </div>
            <div class="score-item">
              <span class="score-label">Effet prix</span>
              <div class="score-track"><div class="score-fill" style="width:{min(100, abs(base['price_effect_pct'])/8*100):.0f}%;background:#f59e0b;"></div></div>
              <span class="score-val" style="color:#f59e0b;">{'+' if base['price_effect_pct'] >= 0 else ''}{base['price_effect_pct']:.3f}%</span>
            </div>
            <div style="border-top:1px solid var(--border);margin-top:10px;padding-top:10px;display:flex;justify-content:space-between;align-items:center;">
              <span style="font-size:12px;font-weight:600;">Total Return (base)</span>
              <span style="font-family:var(--mono);font-size:18px;font-weight:600;color:#22c55e;">+{base['total_pct']:.3f}%</span>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- 4. SCÉNARIOS DIRECTIONNELS -->
    <div class="section" id="scenarios">
      <div class="section-header">
        <span class="sec-num">04</span>
        <span class="sec-title">Scénarios Directionnels - {res['horizon']} Mois</span>
      </div>

      <div class="etr-box">
        <div class="etr-main">
          <div style="font-family:var(--mono);font-size:10px;color:#64748b;letter-spacing:0.1em;text-transform:uppercase;margin-bottom:4px;">Expected Total Return</div>
          <div class="etr-val">+{res['etr']:.2f}%</div>
          <div class="etr-label">Moyenne pondérée par probabilité des 4 scénarios</div>
        </div>
        <div class="etr-formula">
          ETR = Σ (Probabilité x TR)<br>
          = {' + '.join(f"{s['prob']}%x{s['total_pct']:+.1f}%" for s in scen.values())}<br>
          = <strong style="color:#60a5fa;">+{res['etr']:.2f}%</strong>
        </div>
      </div>

      <div class="grid-2-1">
        <div>
          {scenario_cards_html}
        </div>
        <div class="chart-box">
          <div class="chart-title">TR par scénario</div>
          <canvas id="scenChart" height="280"></canvas>
        </div>
      </div>
    </div>

    <!-- 5. MATRICE TOTAL RETURN -->
    <div class="section" id="matrix">
      <div class="section-header">
        <span class="sec-num">05</span>
        <span class="sec-title">Matrice Total Return - delta Spread (colonnes) x delta Taux (lignes)</span>
      </div>
      <div style="font-size:11px;color:var(--muted);margin-bottom:12px;">
        En %. Horizon : {res['horizon']} mois. Positionnement actuel : delta Taux=0, delta Spread=0.
        &nbsp; <span style="background:rgba(34,197,94,0.2);color:#22c55e;padding:2px 6px;border-radius:3px;font-family:var(--mono);font-size:10px;">&gt;4%</span>
        <span style="background:rgba(34,197,94,0.08);color:#4ade80;padding:2px 6px;border-radius:3px;font-family:var(--mono);font-size:10px;margin-left:4px;">2–4%</span>
        <span style="background:rgba(245,158,11,0.15);color:#f59e0b;padding:2px 6px;border-radius:3px;font-family:var(--mono);font-size:10px;margin-left:4px;">0–2%</span>
        <span style="background:rgba(239,68,68,0.15);color:#ef4444;padding:2px 6px;border-radius:3px;font-family:var(--mono);font-size:10px;margin-left:4px;">&lt;0%</span>
      </div>
      <div class="table-wrap">
        <table class="matrix-table" id="matrixTable"></table>
      </div>
    </div>

    <!-- 6. BREAK-EVEN -->
    <div class="section" id="breakeven">
      <div class="section-header">
        <span class="sec-num">06</span>
        <span class="sec-title">Break-Even Analysis</span>
      </div>
      <p style="font-size:12px;color:var(--muted);margin-bottom:14px;">
        Widening de spread maximum avant que le Total Return passe négatif sur l'horizon de {res['horizon']} mois.
        Le carry de <strong style="color:var(--text);">{bond['coupon']:.2f}%</strong> joue le rôle d'amortisseur.
      </p>
      <div class="be-cards">
        <div class="be-card">
          <div class="card-label">Taux stables (delta Rate = 0)</div>
          <div class="be-val">+{res['be_0']:.0f}bps</div>
          <div class="be-sub">Le carry absorbe jusqu'à {res['be_0']:.0f}bps de widening avant TR négatif</div>
        </div>
        <div class="be-card">
          <div class="card-label">Taux +50bps simultanément</div>
          <div class="be-val">+{res['be_50']:.0f}bps</div>
          <div class="be-sub">Scénario de remontée des taux risk-free en parallèle</div>
        </div>
        <div class="be-card">
          <div class="card-label">Taux +100bps simultanément</div>
          <div class="be-val">+{res['be_100']:.0f}bps</div>
          <div class="be-sub">Choc taux sévère - résistance grâce à la duration courte ({res['mod_dur']:.2f}y)</div>
        </div>
      </div>
      <div style="margin-top:14px;background:var(--surface2);border-radius:8px;padding:14px;font-size:12px;color:#94a3b8;line-height:1.7;">
        Le break-even est calculé par dichotomie sur la formule TR. 
        Le coupon élevé de {bond['coupon']:.3f}% agit comme coussin de protection : plus le coupon est élevé, 
        plus l'investisseur peut absorber un écartement des spreads. 
        Comparer avec le scénario def (+120bps) : TR toujours positif, ce qui confirme la solidité du portage.
      </div>
    </div>

    <!-- 7. SCORE CRÉDIT -->
    <div class="section" id="credit">
      <div class="section-header">
        <span class="sec-num">07</span>
        <span class="sec-title">Score de Crédit Interne & Métriques Émetteur</span>
      </div>
      <div class="grid-2">
        <div class="card">
          <div class="chart-title">Score crédit / 100</div>
          <div style="display:flex;align-items:center;gap:16px;margin-bottom:16px;">
            <div style="font-family:var(--mono);font-size:48px;font-weight:600;color:{'#22c55e' if score >= 60 else '#f59e0b' if score >= 45 else '#ef4444'};">
              {score:.0f}
            </div>
            <div>
              <span class="badge {'badge-bb' if score >= 60 else 'badge-b'}">
                {'BB-' if score >= 60 else 'B+' if score >= 50 else 'B'}
              </span>
              <div style="font-size:11px;color:var(--muted);margin-top:4px;">{credit.get('outlook','-')}</div>
            </div>
          </div>
          {''.join(f'<div class="score-item"><span class="score-label">{k.capitalize()}</span><div class="score-track"><div class="score-fill" style="width:{v/[30,20,20,15,15][i]*100:.0f}%;"></div></div><span class="score-val">{v}/{[30,20,20,15,15][i]}</span></div>' for i,(k,v) in enumerate(sc_comp.items()))}
        </div>
        <div class="card">
          <div class="chart-title">Métriques crédit émetteur</div>
          <table>
            <tr><th>Ratio</th><th class="num">Valeur</th><th class="num">Signal</th></tr>
            <tr>
              <td>Levier net (Dette/EBITDA)</td>
              <td class="num" style="font-family:var(--mono);">{credit.get('net_leverage','-')}x</td>
              <td class="num">
                <span style="color:{'#22c55e' if credit.get('net_leverage',99) <= 4.5 else '#f59e0b' if credit.get('net_leverage',99) <= 5.5 else '#ef4444'};">
                  {'✓ Sain' if credit.get('net_leverage',99) <= 4.5 else '⚠ Élevé' if credit.get('net_leverage',99) <= 5.5 else '✗ Risqué'}
                </span>
              </td>
            </tr>
            <tr>
              <td>ICR (EBITDA/Intérêts)</td>
              <td class="num" style="font-family:var(--mono);">{credit.get('icr','-')}x</td>
              <td class="num">
                <span style="color:{'#22c55e' if credit.get('icr',0) >= 3 else '#f59e0b' if credit.get('icr',0) >= 2 else '#ef4444'};">
                  {'✓ Confortable' if credit.get('icr',0) >= 3 else '⚠ Limite' if credit.get('icr',0) >= 2 else '✗ Insuffisant'}
                </span>
              </td>
            </tr>
            <tr>
              <td>Free Cash Flow</td>
              <td class="num" style="font-family:var(--mono);">€{credit.get('fcf_mEUR','-')}M</td>
              <td class="num">
                <span style="color:{'#22c55e' if credit.get('fcf_mEUR',0) > 0 else '#ef4444'};">
                  {'✓ Positif' if credit.get('fcf_mEUR',0) > 0 else '✗ Négatif'}
                </span>
              </td>
            </tr>
            <tr>
              <td>FCF / EBITDA</td>
              <td class="num" style="font-family:var(--mono);">
                {round(credit.get('fcf_mEUR',0)/credit.get('ebitda_mEUR',1)*100, 1) if credit.get('ebitda_mEUR') else '-'}%
              </td>
              <td class="num" style="color:var(--muted);">Cash conversion</td>
            </tr>
            <tr>
              <td>Dette nette</td>
              <td class="num" style="font-family:var(--mono);">€{credit.get('net_debt_mEUR','-')}M</td>
              <td class="num" style="color:var(--muted);">Dette − Trésorerie</td>
            </tr>
          </table>
        </div>
      </div>
    </div>

  </div><!-- /content -->

  <div class="footer">
    <span> {res['date']}</span>
    <span>Mael</span>
  </div>

</div><!-- /main -->
</div><!-- /layout -->

<!-- ── SCRIPTS ─────────────────────────────────────────────── -->
<script>
const MATRIX_DATA = {matrix_json};

// ── Décomposition TR ────────────────────────────────────────
const decompCtx = document.getElementById('decompChart').getContext('2d');
new Chart(decompCtx, {{
  type: 'bar',
  data: {{
    labels: {json.dumps(decomp_labels)},
    datasets: [{{
      data: {json.dumps(decomp_vals)},
      backgroundColor: {json.dumps(decomp_colors)},
      borderRadius: 6,
      borderSkipped: false,
    }}]
  }},
  options: {{
    responsive: true,
    plugins: {{
      legend: {{ display: false }},
      tooltip: {{
        callbacks: {{
          label: ctx => (ctx.parsed.y >= 0 ? '+' : '') + ctx.parsed.y.toFixed(3) + '%'
        }}
      }}
    }},
    scales: {{
      x: {{ grid: {{ color: 'rgba(255,255,255,0.04)' }}, ticks: {{ color: '#64748b', font: {{ size: 11 }} }} }},
      y: {{
        grid: {{ color: 'rgba(255,255,255,0.04)' }},
        ticks: {{ color: '#64748b', font: {{ size: 11 }}, callback: v => v.toFixed(1) + '%' }},
      }}
    }}
  }}
}});

// ── Scénarios bar chart ─────────────────────────────────────
const scenCtx = document.getElementById('scenChart').getContext('2d');
new Chart(scenCtx, {{
  type: 'bar',
  data: {{
    labels: {json.dumps(scenario_labels)},
    datasets: [
      {{
        label: 'Total Return',
        data: {json.dumps(scenario_trs)},
        backgroundColor: {json.dumps(scenario_colors)},
        borderRadius: 6,
        borderSkipped: false,
      }}
    ]
  }},
  options: {{
    indexAxis: 'y',
    responsive: true,
    plugins: {{
      legend: {{ display: false }},
      tooltip: {{
        callbacks: {{
          label: ctx => (ctx.parsed.x >= 0 ? '+' : '') + ctx.parsed.x.toFixed(2) + '%'
        }}
      }}
    }},
    scales: {{
      x: {{
        grid: {{ color: 'rgba(255,255,255,0.04)' }},
        ticks: {{ color: '#64748b', font: {{ size: 11 }}, callback: v => v + '%' }},
      }},
      y: {{ grid: {{ display: false }}, ticks: {{ color: '#64748b', font: {{ size: 11 }} }} }}
    }}
  }}
}});

// ── Matrice TR ──────────────────────────────────────────────
function trColor(val) {{
  if (val >= 4)  return {{ bg: 'rgba(34,197,94,0.22)',  fg: '#4ade80' }};
  if (val >= 2)  return {{ bg: 'rgba(34,197,94,0.10)',  fg: '#86efac' }};
  if (val >= 0)  return {{ bg: 'rgba(245,158,11,0.15)', fg: '#fcd34d' }};
  if (val >= -2) return {{ bg: 'rgba(239,68,68,0.12)',  fg: '#fca5a5' }};
  return         {{ bg: 'rgba(239,68,68,0.25)',         fg: '#f87171' }};
}}

const table = document.getElementById('matrixTable');
const rows = MATRIX_DATA.rows;
const cols = MATRIX_DATA.cols;
const data = MATRIX_DATA.data;

// Header
let thead = '<tr><th style="min-width:80px;">delta Taux \\ delta Spread</th>';
cols.forEach(c => thead += `<th style="text-align:center;">${{c >= 0 ? '+' : ''}}${{c}}</th>`);
thead += '</tr>';
table.innerHTML = thead;

// Body
rows.forEach((r, ri) => {{
  let row = `<tr><th style="font-family:var(--mono);font-size:10px;">${{r >= 0 ? '+' : ''}}${{r}}bps</th>`;
  cols.forEach((c, ci) => {{
    const val = data[ri][ci];
    const col = trColor(val);
    const isBase = r === 0 && c === 0;
    const border = isBase ? 'outline:2px solid #3b82f6;outline-offset:-2px;' : '';
    row += `<td style="background:${{col.bg}};color:${{col.fg}};${{border}}">${{val >= 0 ? '+' : ''}}${{val.toFixed(1)}}%</td>`;
  }});
  row += '</tr>';
  table.innerHTML += row;
}});

// ── Active nav on scroll ────────────────────────────────────
const sections = document.querySelectorAll('.section[id]');
const navItems = document.querySelectorAll('.nav-item');
const observer = new IntersectionObserver(entries => {{
  entries.forEach(e => {{
    if (e.isIntersecting) {{
      navItems.forEach(n => n.classList.remove('active'));
      const target = document.querySelector(`.nav-item[href="#${{e.target.id}}"]`);
      if (target) target.classList.add('active');
    }}
  }});
}}, {{ threshold: 0.4 }});
sections.forEach(s => observer.observe(s));
</script>
</body>
</html>"""

    Path(output_path).write_text(html, encoding="utf-8")
    print(f"\n  ✓ Rapport généré : {output_path}")


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Bond Analyzer - Générateur de rapports obligataires HY"
    )
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default=None,
                        help="Charger un émetteur préconfiguré")
    parser.add_argument("--no-interactive", action="store_true",
                        help="Utiliser le preset sans saisie interactive")
    parser.add_argument("--horizon", type=int, default=12,
                        help="Horizon d'analyse en mois (défaut: 12)")
    parser.add_argument("--output", default="bond_report.html",
                        help="Fichier HTML de sortie")
    args = parser.parse_args()

    print("\n" + "═" * 60)
    print("  BOND ANALYZER v1.0")
    print("  Générateur Interactif de Rapports Obligataires HY")
    print("═" * 60)

    # ── Chargement des données ────────────────────────────────
    if args.no_interactive or args.preset:
        preset_key = args.preset or DEFAULT_PRESET
        print(f"\n  → Preset chargé : {preset_key.upper()}")
        p = PRESETS[preset_key]
        bond, market, credit = p["bond"], p["market"], p["credit"]
        horizon = args.horizon
    else:
        print("\n  Tapez 'loxam' ou 'picard' pour utiliser un preset,")
        print("  ou appuyez sur Entrée pour saisir manuellement.\n")
        choice = input("  Preset ? [loxam] : ").strip().lower()
        if choice in PRESETS:
            p = PRESETS[choice]
            bond, market, credit = p["bond"], p["market"], p["credit"]
            horizon = args.horizon
        else:
            data = interactive_input()
            bond, market, credit, horizon = (
                data["bond"], data["market"], data["credit"], data["horizon"]
            )

    # ── Analyse ───────────────────────────────────────────────
    print(f"\n  ▶ Calcul du pricing ({bond['name']})...")
    res = run_full_analysis(bond, market, credit, horizon)

    print(f"    YTM       : {res['ytm']:.4f}%")
    print(f"    YTW       : {res['ytw']['yield']:.4f}%  ({res['ytw']['label']})")
    print(f"    Mod. Dur  : {res['mod_dur']:.4f}")
    print(f"    DV01      : {res['dv01']:.6f}")
    print(f"    Convexité : {res['convexity']:.4f}")

    print(f"\n  ▶ Scénarios ({horizon}M)...")
    for key, s in res["scenarios"].items():
        print(f"    {s['label']:35s} TR: {s['total_pct']:+.3f}%")
    print(f"    Expected TR (probabilisé) : {res['etr']:+.3f}%")
    print(f"    Break-even spread (delta rate=0) : +{res['be_0']:.0f}bps")

    print(f"\n  ▶ Génération du rapport HTML...")
    render_report(res, args.output)
    print(f"\n  Ouvrez {args.output} dans votre navigateur.\n")


if __name__ == "__main__":
    main()