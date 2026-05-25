"""
╔══════════════════════════════════════════════════════════════════════════════╗
║              PAIRS TRADING BACKTEST — MEAN REVERSION STRATEGY               ║
║                   Versione con costi reali e fiscalità italiana              ║
╚══════════════════════════════════════════════════════════════════════════════╝

UTILIZZO:
    python pairs_trading_backtest.py
    python pairs_trading_backtest.py --ticker_a UCG.MI --ticker_b ISP.MI --start 2019-01-01 --end 2024-12-31
    oppure: from pairs_trading_backtest import run_full_backtest

DIPENDENZE:
    pip install yfinance statsmodels pandas numpy matplotlib scipy

ANTI-LOOK-AHEAD BIAS:
    L'hedge ratio beta viene stimato con OLS su una finestra rolling:
    ad ogni giorno t si usano SOLO i precedenti ZSCORE_WINDOW giorni.
    Lo z-score usa la stessa finestra rolling. Non vengono usati dati futuri.

STRUTTURA DEI COSTI:
    Ogni round-trip = 4 ordini (open_A, open_B, close_A, close_B).
    Su ogni ordine: commissione % + commissione fissa + slippage %.
    Short borrow: addebitato giornalmente pro-rata.
    Tasse: 26% sulle plusvalenze nette (con carry-forward delle minusvalenze).
"""

# ==============================================================================
# PARAMETRI CONFIGURABILI — modifica qui prima di lanciare lo script
# ==============================================================================

# --- Titoli e periodo ---
TICKER_A   = "INTC"          # Primo titolo (es. Intel)
TICKER_B   = "AMD"           # Secondo titolo (es. AMD — stesso settore!)
START_DATE = "2018-01-01"    # Data inizio backtest (YYYY-MM-DD)
END_DATE   = "2024-12-31"    # Data fine backtest

# --- Parametri della strategia ---
ZSCORE_WINDOW = 60    # Finestra rolling (giorni) per media/std dello spread
ENTRY_ZSCORE  = 2.0   # Apri trade quando |z-score| > ENTRY_ZSCORE
EXIT_ZSCORE   = 0.5   # Chiudi trade quando |z-score| < EXIT_ZSCORE
STOP_LOSS_Z   = 3.5   # Stop loss: chiudi se |z-score| > STOP_LOSS_Z
                       # (protezione da rottura permanente della cointegrazione)

# --- Dimensionamento posizione ---
CAPITAL       = 100_000.0  # Capitale iniziale (€ o $)
LEG_FRACTION  = 0.45       # Frazione del capitale corrente allocata per gamba
                            # 0.45 → 45k su A + 45k su B = 90% investito
                            # (il restante 10% è buffer per i costi)

# --- Costi di transazione ---
#
# COMMISSIONI (pagate a ogni ordine di acquisto/vendita)
# Interactive Brokers Pro: ~0.05% | Degiro: ~0.10% | broker IT medio: 0.10–0.30%
COMMISSION_PCT   = 0.001   # 0.10% del valore dell'ordine
COMMISSION_FIXED = 0.0     # Costo fisso aggiuntivo per ordine (es. 1.0 = 1€)
                            # Metti 0.0 se vuoi solo la commissione percentuale.

# SLIPPAGE BID-ASK (costo implicito di esecuzione a prezzi sfavorevoli)
# Large-cap S&P500/DAX liquidi: 0.01–0.03% | mid-cap: 0.05–0.15%
SLIPPAGE_PCT     = 0.0005  # 0.05% per lato (sottratto a ogni ordine)

# SHORT BORROW RATE (tasso annualizzato per prendere in prestito le azioni)
# Easy-to-borrow (titoli S&P500 grandi): 0.25–0.50%
# Hard-to-borrow (titoli piccoli/short-squeeze): 1%–10%+
SHORT_BORROW_RATE = 0.005  # 0.50% annuo sul valore nozionale della gamba short

# TASSAZIONE ITALIANA SULLE PLUSVALENZE (art. 5 D.Lgs. 461/97)
# Le minusvalenze compensano le plusvalenze nei 4 anni successivi
# Qui si usa un approccio semplificato: carry-forward nel perido del backtest
ITALIAN_TAX_RATE = 0.26    # 26% sulle plusvalenze nette

# ==============================================================================
# IMPORTAZIONI
# ==============================================================================

import sys
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec

try:
    import yfinance as yf
except ImportError:
    sys.exit("❌  Installa yfinance:  pip install yfinance")

try:
    from statsmodels.tsa.stattools import coint, adfuller
    from statsmodels.regression.linear_model import OLS
    from statsmodels.tools import add_constant
except ImportError:
    sys.exit("❌  Installa statsmodels:  pip install statsmodels")

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# ==============================================================================
# 1. SCARICAMENTO E PULIZIA DATI
# ==============================================================================

def download_prices(ticker_a: str, ticker_b: str,
                    start: str, end: str) -> pd.DataFrame:
    """
    Scarica i prezzi adjusted close da Yahoo Finance per due ticker.

    Gestisce:
    - Ticker non validi (eccezione chiara)
    - Date mancanti/disallineate tra i due titoli (inner join + ffill limitato)

    Ritorna un DataFrame con colonne ['A', 'B'] indicizzato per data.
    """
    print(f"\n{'='*62}")
    print(f"  SCARICAMENTO DATI: {ticker_a} vs {ticker_b}")
    print(f"  Periodo: {start}  →  {end}")
    print(f"{'='*62}")

    tickers = [ticker_a, ticker_b]
    raw = yf.download(tickers, start=start, end=end,
                      auto_adjust=True, progress=False)

    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"]
    else:
        raise ValueError(
            f"Impossibile scaricare dati MultiTicker. "
            f"Verifica i ticker: {tickers}"
        )

    for t in tickers:
        if t not in close.columns:
            raise ValueError(f"Ticker '{t}' non trovato su Yahoo Finance.")
        if close[t].isna().all():
            raise ValueError(
                f"Ticker '{t}': tutti i prezzi sono NaN. "
                f"Verifica il simbolo (es. per Borsa Italiana usa '.MI')."
            )

    df = close[[ticker_a, ticker_b]].copy()
    df.columns = ["A", "B"]

    n_raw = len(df)
    # Forward-fill max 3 giorni (festività asincrone tra mercati diversi)
    df.ffill(limit=3, inplace=True)
    df.dropna(inplace=True)
    n_clean = len(df)

    print(f"  Righe scaricate: {n_raw}  →  dopo pulizia: {n_clean} giorni di trading")
    if n_raw - n_clean > 0:
        print(f"  (Rimossi {n_raw - n_clean} righe con dati mancanti)")

    min_rows = ZSCORE_WINDOW * 3
    if n_clean < min_rows:
        raise ValueError(
            f"Dati insufficienti: {n_clean} giorni < minimo richiesto "
            f"({min_rows} = {ZSCORE_WINDOW}gg × 3). Allarga il periodo."
        )

    print(f"  Range effettivo: {df.index[0].date()} → {df.index[-1].date()}")
    return df


# ==============================================================================
# 2. ANALISI STATISTICA PRELIMINARE
# ==============================================================================

def statistical_analysis(df: pd.DataFrame) -> dict:
    """
    Esegue l'analisi statistica sulla coppia:
      - Correlazione di Pearson (prezzi e log-prezzi)
      - Test di cointegrazione Engle-Granger (statsmodels)
      - Stima OLS dell'hedge ratio su tutto il dataset (solo per report)
      - ADF test sullo spread per verificare la stazionarietà

    Ritorna un dizionario con tutti i risultati numerici.
    ATTENZIONE: questa analisi usa l'intero dataset. È corretta per il
    report preliminare, ma nel backtest l'hedge ratio viene ricalcolato
    con OLS rolling per evitare look-ahead bias.
    """
    print(f"\n{'='*62}")
    print("  ANALISI STATISTICA PRELIMINARE")
    print(f"{'='*62}")

    results = {}
    log_a = np.log(df["A"])
    log_b = np.log(df["B"])

    # --- Correlazione ---
    corr      = df["A"].corr(df["B"])
    corr_log  = log_a.corr(log_b)
    results["correlation"]     = corr
    results["correlation_log"] = corr_log
    print(f"\n  Correlazione Pearson (prezzi):       {corr:.4f}")
    print(f"  Correlazione Pearson (log-prezzi):   {corr_log:.4f}")

    # --- Test di cointegrazione Engle-Granger ---
    # H0: nessuna cointegrazione. Se p ≤ 0.05 → rifiuto H0 → cointegrati.
    # Usa log-prezzi per ridurre eteroschedasticità.
    coint_t, pvalue, crit_values = coint(log_a, log_b)
    results["coint_pvalue"] = pvalue
    results["coint_t_stat"] = coint_t
    results["coint_crit"]   = crit_values

    print(f"\n  ── Test Cointegrazione (Engle-Granger) ──")
    print(f"     Statistica t:   {coint_t:.4f}")
    print(f"     P-value:        {pvalue:.4f}")
    print(f"     Valori critici: 1%={crit_values[0]:.3f}, "
          f"5%={crit_values[1]:.3f}, 10%={crit_values[2]:.3f}")

    if pvalue <= 0.01:
        print(f"     → ✓ FORTEMENTE cointegrata (p ≤ 0.01)")
        results["cointegrated"] = True
    elif pvalue <= 0.05:
        print(f"     → ✓ Cointegrata al 5% (p ≤ 0.05)")
        results["cointegrated"] = True
    elif pvalue <= 0.10:
        print(f"     → ⚠  Cointegrazione debole (0.05 < p ≤ 0.10)")
        results["cointegrated"] = False
    else:
        results["cointegrated"] = False
        print()
        print(f"  ┌──────────────────────────────────────────────────────────┐")
        print(f"  │  ⛔  ATTENZIONE: LA COPPIA NON È COINTEGRATA              │")
        print(f"  │                                                           │")
        print(f"  │  P-value = {pvalue:.4f} > 0.05                               │")
        print(f"  │  La strategia di mean-reversion NON ha basi statistiche   │")
        print(f"  │  su questo dataset e in questo periodo.                   │")
        print(f"  │                                                           │")
        print(f"  │  Il backtest viene eseguito lo stesso per scopi           │")
        print(f"  │  illustrativi, ma i risultati NON sono affidabili.        │")
        print(f"  │  Prova con una coppia diversa (stesso settore/ETF).       │")
        print(f"  └──────────────────────────────────────────────────────────┘")

    # --- OLS hedge ratio (full sample, solo per report) ---
    X = add_constant(log_b.values)
    ols_res = OLS(log_a.values, X).fit()
    beta  = ols_res.params[1]
    alpha = ols_res.params[0]
    results["hedge_ratio"] = beta
    results["alpha"]       = alpha
    results["ols_r2"]      = ols_res.rsquared

    print(f"\n  ── OLS Hedge Ratio (full sample — solo report, NON usato nel backtest) ──")
    print(f"     beta (hedge ratio): {beta:.4f}")
    print(f"     alpha (intercetta): {alpha:.4f}")
    print(f"     R²:                 {ols_res.rsquared:.4f}")
    print(f"     → Spread = log(A) - {beta:.4f}·log(B) - {alpha:.4f}")

    # --- ADF test sulla stazionarietà dello spread ---
    spread_full = log_a - beta * log_b - alpha
    adf_stat, adf_pval, *_ = adfuller(spread_full.dropna())
    results["adf_pvalue"] = adf_pval
    results["adf_stat"]   = adf_stat

    print(f"\n  ── ADF Test stazionarietà spread (full-sample) ──")
    print(f"     Statistica ADF: {adf_stat:.4f}")
    print(f"     P-value:        {adf_pval:.4f}")
    if adf_pval < 0.05:
        print(f"     → ✓ Spread stazionario (mean-reversion plausibile)")
    else:
        print(f"     → ⚠  Spread NON stazionario (mean-reversion NON garantita)")

    return results


# ==============================================================================
# 3. SPREAD E Z-SCORE (ROLLING — ZERO LOOK-AHEAD BIAS)
# ==============================================================================

def compute_spread_and_zscore(df: pd.DataFrame,
                               window: int = ZSCORE_WINDOW) -> pd.DataFrame:
    """
    Calcola lo spread e lo z-score in modo rigoroso, senza look-ahead bias.

    METODO:
      Per ogni giorno t:
        1. Stima l'hedge ratio beta_t con OLS sui [t-window, t) giorni precedenti.
        2. Spread_t = log(A_t) - beta_t·log(B_t) - alpha_t
        3. Rolling mean e std dello spread: anche queste usano solo [t-window, t).
        4. Z_t = (Spread_t - mean_t) / std_t

    NOTA: le prime `window` osservazioni hanno beta NaN → vengono escluse
    automaticamente da run_backtest().
    La regressione rolling è O(n·window) — qualche secondo su 2000 righe.
    """
    log_a   = np.log(df["A"].values)
    log_b   = np.log(df["B"].values)
    n       = len(df)
    betas   = np.full(n, np.nan)
    alphas  = np.full(n, np.nan)

    ones = np.ones(window)
    for i in range(window, n):
        lb_w = log_b[i - window: i]
        la_w = log_a[i - window: i]
        # OLS: la = alpha + beta*lb
        X = np.column_stack([ones, lb_w])
        try:
            coefs, _, _, _ = np.linalg.lstsq(X, la_w, rcond=None)
            alphas[i] = coefs[0]
            betas[i]  = coefs[1]
        except np.linalg.LinAlgError:
            pass  # NaN → riga esclusa dal backtest

    df2 = df.copy()
    df2["log_A"]  = log_a
    df2["log_B"]  = log_b
    df2["beta"]   = betas
    df2["alpha"]  = alphas

    # Spread punto per punto con il beta rolling stimato in t
    df2["spread"] = df2["log_A"] - df2["beta"] * df2["log_B"] - df2["alpha"]

    # Rolling mean e std: usa min_periods=window per non avere stime spurie
    roll = df2["spread"].rolling(window=window, min_periods=window)
    df2["spread_mean"] = roll.mean()
    df2["spread_std"]  = roll.std()
    df2["zscore"]      = (df2["spread"] - df2["spread_mean"]) / df2["spread_std"]

    valid = df2["zscore"].notna().sum()
    print(f"  Osservazioni con z-score valido: {valid} / {n}")
    return df2


# ==============================================================================
# 4. LOGICA DI TRADING CON GESTIONE COSTI
# ==============================================================================

def _order_cost(price: float, qty: float) -> float:
    """
    Calcola il costo totale di un singolo ordine (commissione + slippage).
    qty è il numero di azioni (sempre positivo in input).
    """
    notional = price * qty
    return notional * (COMMISSION_PCT + SLIPPAGE_PCT) + COMMISSION_FIXED


def run_backtest(df: pd.DataFrame) -> dict:
    """
    Esegue il backtest della strategia pairs trading mean-reversion.

    DESIGN EQUITY CURVE (corretto, senza bug di mark-to-market):
      - `cum_gross_pnl` accumula i PnL lordi dei trade chiusi
        (lordo = solo slippage+commissioni, senza tasse)
      - `cum_net_pnl` accumula i PnL netti (dopo tutti i costi e tasse)
      - Ogni giorno, l'equity viene calcolata come:
            equity_gross = CAPITAL + cum_gross_pnl + unrealized_gross_today
            equity_net   = CAPITAL + cum_net_pnl   + unrealized_gross_today
                         - costi_apertura_già_pagati - borrow_accumulato
      - `unrealized_gross_today` = P&L dalla variazione di prezzo dall'apertura
        (questo non ha mai bug di doppio-conteggio perché si ricalcola da zero
         ogni giorno usando entry_price, non sommando incrementi)

    COSTI PER ROUND-TRIP (4 ordini):
      - Open A  (long o short): _order_cost(pa, shares_a)
      - Open B  (short o long): _order_cost(pb, shares_b)
      - Close A:                _order_cost(pa_close, shares_a)
      - Close B:                _order_cost(pb_close, shares_b)
      - Short borrow: addebitato giornalmente pro-rata dal giorno di apertura
      - Tasse: 26% sulle plusvalenze nette (con carry-forward minusvalenze)
    """
    # Lavora solo sulle righe con z-score disponibile (escludi warm-up)
    data = df.dropna(subset=["zscore", "beta"]).copy()
    # Salva le date PRIMA del reset_index, poi resetta per accesso O(1)
    dates_arr  = data.index.to_numpy()          # DatetimeIndex → array di Timestamp
    data = data.reset_index(drop=True)          # indice intero per slicing veloce
    pa_arr     = data["A"].values
    pb_arr     = data["B"].values
    z_arr      = data["zscore"].values
    n          = len(data)

    # ── Stato della posizione ────────────────────────────────────────────────
    position      = 0        # 0=flat | +1=long A/short B | -1=short A/long B
    entry_idx     = -1       # indice giorno di apertura
    entry_pa      = 0.0      # prezzo A all'apertura
    entry_pb      = 0.0      # prezzo B all'apertura
    shares_a      = 0.0      # numero azioni A (sign: positivo=long, negativo=short)
    shares_b      = 0.0      # numero azioni B (sign: positivo=long, negativo=short)
    cost_open     = 0.0      # costi pagati all'apertura (comm + slippage)
    accum_borrow  = 0.0      # borrow cost accumulato giornalmente

    # ── Accumulatori PnL (separati per gross e net) ──────────────────────────
    cum_gross_pnl = 0.0      # somma PnL lordi dei trade chiusi
    cum_net_pnl   = 0.0      # somma PnL netti dei trade chiusi
    tax_carry     = 0.0      # minusvalenze da compensare (fiscalità IT)

    # ── Output ───────────────────────────────────────────────────────────────
    equity_gross_arr = np.full(n, np.nan)
    equity_net_arr   = np.full(n, np.nan)
    trades           = []    # lista trade chiusi

    for i in range(n):
        pa = pa_arr[i]
        pb = pb_arr[i]
        z  = z_arr[i]
        today = dates_arr[i]

        # ── Daily borrow cost (se posizione aperta) ──────────────────────────
        if position != 0:
            # Borrow sul valore corrente della gamba short
            short_notional = abs(shares_b if position == +1 else shares_a) * (pb if position == +1 else pa)
            daily_borrow   = short_notional * (SHORT_BORROW_RATE / 252)
            accum_borrow  += daily_borrow

        # ── Calcola unrealized P&L corrente (dal prezzo d'entrata) ──────────
        # Ricalcolo da zero ogni giorno → nessun bug di doppio conteggio
        if position == +1:
            # Long A: guadagno se pa sale; short B: guadagno se pb scende
            unrealized_gross = (shares_a * (pa - entry_pa) +
                                abs(shares_b) * (entry_pb - pb))
        elif position == -1:
            # Short A: guadagno se pa scende; long B: guadagno se pb sale
            unrealized_gross = (abs(shares_a) * (entry_pa - pa) +
                                shares_b * (pb - entry_pb))
        else:
            unrealized_gross = 0.0

        # ── EQUITY CORRENTE (mark-to-market) ─────────────────────────────────
        # gross: nessuna deduzione costi operativi (solo PnL di prezzo)
        equity_gross_arr[i] = CAPITAL + cum_gross_pnl + unrealized_gross

        # net: deduco costi già pagati (apertura + borrow) e mantiene le tasse
        #      differite alla chiusura (come nella realtà)
        equity_net_arr[i] = (CAPITAL + cum_net_pnl + unrealized_gross
                             - cost_open - accum_borrow)

        # ── USCITA DA POSIZIONE ───────────────────────────────────────────────
        should_exit = False
        exit_reason = ""
        if position == +1:
            if z < EXIT_ZSCORE:
                should_exit = True; exit_reason = "target"
            elif z > STOP_LOSS_Z:
                should_exit = True; exit_reason = "stop_loss"
        elif position == -1:
            if z > -EXIT_ZSCORE:
                should_exit = True; exit_reason = "target"
            elif z < -STOP_LOSS_Z:
                should_exit = True; exit_reason = "stop_loss"

        if should_exit:
            # PnL lordo (solo movimenti di prezzo)
            pnl_gross = unrealized_gross

            # Costi di chiusura
            cost_close = _order_cost(pa, abs(shares_a)) + _order_cost(pb, abs(shares_b))

            # PnL al netto di tutti i costi operativi (ma prima delle tasse)
            pnl_net_pretax = pnl_gross - cost_open - cost_close - accum_borrow

            # Fiscalità italiana: 26% sulle plusvalenze, carry-forward minusvalenze
            taxable_income = pnl_net_pretax + tax_carry
            if taxable_income > 0:
                tax = taxable_income * ITALIAN_TAX_RATE
                tax_carry = 0.0
            else:
                tax = 0.0
                tax_carry = taxable_income  # riporto a nuovo

            pnl_net = pnl_net_pretax - tax

            # Aggiorna accumulatori dei trade chiusi
            cum_gross_pnl += pnl_gross - cost_open - cost_close - accum_borrow
            cum_net_pnl   += pnl_net

            entry_date_pd = pd.Timestamp(dates_arr[entry_idx]) if entry_idx >= 0 else None
            today_pd      = pd.Timestamp(today)
            days_held     = (today_pd - entry_date_pd).days if entry_date_pd else 0

            trades.append({
                "entry_date":  entry_date_pd,
                "exit_date":   today_pd,
                "direction":   "long_A/short_B" if position == +1 else "short_A/long_B",
                "exit_reason": exit_reason,
                "days_held":   days_held,
                "entry_z":     round(z_arr[entry_idx], 3),
                "exit_z":      round(z, 3),
                "pnl_gross":   round(pnl_gross, 2),
                "open_costs":  round(cost_open, 2),
                "close_costs": round(cost_close, 2),
                "borrow_cost": round(accum_borrow, 2),
                "tax":         round(tax, 2),
                "pnl_net":     round(pnl_net, 2),
            })

            # Reset stato
            position = 0; entry_idx = -1
            shares_a = 0.0; shares_b = 0.0
            cost_open = 0.0; accum_borrow = 0.0

            # Ricalcola equity dopo la chiusura (unrealized ora = 0)
            equity_gross_arr[i] = CAPITAL + cum_gross_pnl
            equity_net_arr[i]   = CAPITAL + cum_net_pnl

        # ── APERTURA NUOVA POSIZIONE ──────────────────────────────────────────
        if position == 0:
            open_long_a  = z < -ENTRY_ZSCORE   # z basso: A sottovalutata → long A
            open_short_a = z >  ENTRY_ZSCORE    # z alto:  A sopravvalutata → short A

            if open_long_a or open_short_a:
                position  = +1 if open_long_a else -1
                entry_idx = i
                entry_pa  = pa
                entry_pb  = pb

                # Sizing: LEG_FRACTION del capitale netto corrente per gamba
                current_capital = equity_net_arr[i]
                leg_cap = current_capital * LEG_FRACTION

                if position == +1:
                    shares_a = +leg_cap / pa   # long A
                    shares_b = -leg_cap / pb   # short B (segno negativo)
                else:
                    shares_a = -leg_cap / pa   # short A
                    shares_b = +leg_cap / pb   # long B

                cost_open    = _order_cost(pa, abs(shares_a)) + _order_cost(pb, abs(shares_b))
                accum_borrow = 0.0

                # Ricalcola equity dopo l'apertura (unrealized = 0, costi già pagati)
                equity_gross_arr[i] = CAPITAL + cum_gross_pnl
                equity_net_arr[i]   = CAPITAL + cum_net_pnl - cost_open

    # ── Gestisci posizione ancora aperta alla fine del backtest ──────────────
    if position != 0:
        pa_last   = pa_arr[-1]
        pb_last   = pb_arr[-1]
        today_pd  = pd.Timestamp(dates_arr[-1])
        entry_date_pd = pd.Timestamp(dates_arr[entry_idx])
        days_held = (today_pd - entry_date_pd).days

        if position == +1:
            pnl_gross = (shares_a * (pa_last - entry_pa) +
                         abs(shares_b) * (entry_pb - pb_last))
        else:
            pnl_gross = (abs(shares_a) * (entry_pa - pa_last) +
                         shares_b * (pb_last - entry_pb))

        cost_close     = _order_cost(pa_last, abs(shares_a)) + _order_cost(pb_last, abs(shares_b))
        pnl_net_pretax = pnl_gross - cost_open - cost_close - accum_borrow
        taxable_income = pnl_net_pretax + tax_carry
        tax = max(0.0, taxable_income * ITALIAN_TAX_RATE)
        pnl_net = pnl_net_pretax - tax

        trades.append({
            "entry_date":  entry_date_pd,
            "exit_date":   today_pd,
            "direction":   "long_A/short_B" if position == +1 else "short_A/long_B",
            "exit_reason": "fine_backtest",
            "days_held":   days_held,
            "entry_z":     round(z_arr[entry_idx], 3),
            "exit_z":      round(z_arr[-1], 3),
            "pnl_gross":   round(pnl_gross, 2),
            "open_costs":  round(cost_open, 2),
            "close_costs": round(cost_close, 2),
            "borrow_cost": round(accum_borrow, 2),
            "tax":         round(tax, 2),
            "pnl_net":     round(pnl_net, 2),
        })

    # ── Costruisci Serie pandas per equity curve ─────────────────────────────
    idx = pd.DatetimeIndex(dates_arr)
    equity_gross_s = pd.Series(equity_gross_arr, index=idx)
    equity_net_s   = pd.Series(equity_net_arr,   index=idx)

    # Forward-fill eventuali NaN residui (non dovrebbero esserci)
    equity_gross_s.ffill(inplace=True)
    equity_net_s.ffill(inplace=True)

    return {
        "trades":       pd.DataFrame(trades) if trades else pd.DataFrame(),
        "equity_gross": equity_gross_s,
        "equity_net":   equity_net_s,
        "data":         df.dropna(subset=["zscore"]),
    }


# ==============================================================================
# 5. METRICHE DI PERFORMANCE
# ==============================================================================

def compute_metrics(equity: pd.Series, trades_df: pd.DataFrame,
                    pnl_col: str = "pnl_net") -> dict:
    """
    Calcola le principali metriche da una equity curve giornaliera.

    pnl_col: 'pnl_net' per metriche nette, 'pnl_gross_adj' per lorde
    """
    rets = equity.pct_change().dropna()
    total_return = (equity.iloc[-1] / equity.iloc[0] - 1) * 100

    # Sharpe annualizzato (risk-free = 0%)
    sharpe = (rets.mean() / rets.std() * np.sqrt(252)) if rets.std() > 1e-10 else 0.0

    # Sortino: usa solo ritorni negativi al denominatore
    neg_rets = rets[rets < 0]
    sortino = (rets.mean() / neg_rets.std() * np.sqrt(252)) if len(neg_rets) > 5 and neg_rets.std() > 1e-10 else 0.0

    # Max drawdown
    cummax = equity.cummax()
    dd     = (equity - cummax) / cummax
    max_dd = dd.min() * 100

    calmar = (total_return / abs(max_dd)) if abs(max_dd) > 1e-6 else 0.0

    m = {
        "total_return_pct": round(total_return, 2),
        "final_capital":    round(equity.iloc[-1], 2),
        "sharpe":           round(sharpe, 3),
        "sortino":          round(sortino, 3),
        "max_drawdown_pct": round(max_dd, 2),
        "calmar":           round(calmar, 3),
    }

    if not trades_df.empty and pnl_col in trades_df.columns:
        col    = trades_df[pnl_col]
        n      = len(trades_df)
        wins   = (col > 0).sum()
        losses = n - wins
        avg_w  = col[col > 0].mean() if wins  > 0 else 0.0
        avg_l  = col[col <= 0].mean() if losses > 0 else 0.0
        pf     = abs(avg_w / avg_l) if avg_l != 0 else float("inf")

        m.update({
            "n_trades":      n,
            "win_rate":      round(wins / n * 100, 1) if n > 0 else 0.0,
            "avg_pnl":       round(col.mean(), 2),
            "avg_win":       round(avg_w, 2),
            "avg_loss":      round(avg_l, 2),
            "profit_factor": round(pf, 3),
            "n_stop_loss":   int((trades_df["exit_reason"] == "stop_loss").sum()),
        })
    return m


# ==============================================================================
# 6. STAMPA RISULTATI
# ==============================================================================

def print_results(gm: dict, nm: dict,
                  trades_df: pd.DataFrame,
                  stat_res: dict) -> None:
    """
    Stampa i risultati in modo chiaro e onesto.
    gm = gross metrics, nm = net metrics
    """
    SEP = f"{'='*62}"

    print(f"\n{SEP}")
    print("  RIEPILOGO PARAMETRI COSTI")
    print(SEP)
    leg = CAPITAL * LEG_FRACTION
    rtt = leg * 2 * (COMMISSION_PCT + SLIPPAGE_PCT) * 2   # stima round-trip
    print(f"  Commissione per ordine:       {COMMISSION_PCT*100:.3f}% + {COMMISSION_FIXED:.2f}€ fissi")
    print(f"  Slippage per lato:            {SLIPPAGE_PCT*100:.3f}%")
    print(f"  Short borrow rate:            {SHORT_BORROW_RATE*100:.2f}% annuo")
    print(f"  Tassazione plusvalenze:       {ITALIAN_TAX_RATE*100:.0f}%")
    print(f"  Costo stimato per round-trip: {rtt:.0f}€  ({rtt/leg*100:.3f}% del capitale/gamba)")
    print(f"  Nota: ogni trade = 4 ordini (apri A, apri B, chiudi A, chiudi B)")

    print(f"\n{SEP}")
    print("  RISULTATI — LORDO vs NETTO (dopo costi + tasse IT 26%)")
    print(SEP)
    print(f"\n  {'Metrica':<35} {'LORDO':>12}  {'NETTO':>12}")
    print(f"  {'-'*59}")

    def fmt_pct(v):  return f"{v:+.2f}%" if v != 0 else f"{v:.2f}%"
    def fmt_eur(v):  return f"{v:,.0f}€"
    def fmt_flt(v):  return f"{v:.3f}"

    rows = [
        ("Rendimento Totale",  fmt_pct(gm["total_return_pct"]),  fmt_pct(nm["total_return_pct"])),
        ("Capitale Finale",    fmt_eur(gm["final_capital"]),      fmt_eur(nm["final_capital"])),
        ("Sharpe Ratio (ann)", fmt_flt(gm["sharpe"]),             fmt_flt(nm["sharpe"])),
        ("Sortino Ratio",      fmt_flt(gm["sortino"]),            fmt_flt(nm["sortino"])),
        ("Max Drawdown",       fmt_pct(gm["max_drawdown_pct"]),   fmt_pct(nm["max_drawdown_pct"])),
        ("Calmar Ratio",       fmt_flt(gm["calmar"]),             fmt_flt(nm["calmar"])),
    ]
    for lbl, g, n in rows:
        print(f"  {lbl:<35} {g:>12}  {n:>12}")

    if "n_trades" in nm:
        print(f"\n  {'Statistiche per trade':<35}")
        print(f"  {'-'*59}")
        trade_rows = [
            ("Numero di trade",          f"{nm['n_trades']:>12}",     f"{nm['n_trades']:>12}"),
            ("Win Rate",                 f"{gm.get('win_rate',0):>11.1f}%",  f"{nm['win_rate']:>11.1f}%"),
            ("PnL medio per trade",      f"{gm.get('avg_pnl',0):>11.0f}€",  f"{nm['avg_pnl']:>11.0f}€"),
            ("PnL medio vincita",        f"{gm.get('avg_win',0):>11.0f}€",  f"{nm['avg_win']:>11.0f}€"),
            ("PnL medio perdita",        f"{gm.get('avg_loss',0):>11.0f}€", f"{nm['avg_loss']:>11.0f}€"),
            ("Profit Factor",            f"{gm.get('profit_factor',0):>12.3f}", f"{nm['profit_factor']:>12.3f}"),
            ("N. stop loss attivati",    f"{gm.get('n_stop_loss',0):>12}",   f"{nm.get('n_stop_loss',0):>12}"),
        ]
        for lbl, g, n in trade_rows:
            print(f"  {lbl:<35} {g:>12}  {n:>12}")

    # Dettaglio costi aggregati
    if not trades_df.empty:
        tot_open  = trades_df["open_costs"].sum()
        tot_close = trades_df["close_costs"].sum()
        tot_borr  = trades_df["borrow_cost"].sum()
        tot_tax   = trades_df["tax"].sum()
        tot_all   = tot_open + tot_close + tot_borr + tot_tax
        pnl_g     = trades_df["pnl_gross"].sum()
        pnl_n     = trades_df["pnl_net"].sum()

        print(f"\n  {'Dettaglio costi cumulativi':<35}")
        print(f"  {'-'*59}")
        print(f"  {'PnL lordo (somma trade)':<35} {pnl_g:>+12.0f}€")
        print(f"  {'  − Commissioni apertura':<35} {-tot_open:>+12.0f}€")
        print(f"  {'  − Commissioni chiusura':<35} {-tot_close:>+12.0f}€")
        print(f"  {'  − Short borrow cost':<35} {-tot_borr:>+12.0f}€")
        print(f"  {'  − Tasse 26%':<35} {-tot_tax:>+12.0f}€")
        print(f"  {'  ═ Totale costi':<35} {-tot_all:>+12.0f}€")
        print(f"  {'PnL netto':<35} {pnl_n:>+12.0f}€")
        if abs(pnl_g) > 1:
            erosion = tot_all / abs(pnl_g) * 100
            print(f"\n  ⚠  I costi hanno eroso il {erosion:.1f}% del PnL lordo assoluto")
        elif pnl_g <= 0:
            print(f"\n  ⚠  Strategia in perdita anche al lordo dei costi")

    # Motivi di uscita
    if not trades_df.empty and "exit_reason" in trades_df.columns:
        print(f"\n  {'Motivi di uscita':<35}")
        print(f"  {'-'*59}")
        for reason, count in trades_df["exit_reason"].value_counts().items():
            pct = count / len(trades_df) * 100
            print(f"  {str(reason):<35} {count:>4} ({pct:.0f}%)")

    # ══════════════════════════════════════════════════════════
    #  VERDETTO FINALE
    # ══════════════════════════════════════════════════════════
    print(f"\n{'█'*62}")
    print("  VERDETTO FINALE")
    print(f"{'█'*62}")

    cointegrated   = stat_res.get("cointegrated", False)
    coint_pval     = stat_res.get("coint_pvalue", 1.0)
    gross_positive = gm["total_return_pct"] > 0
    net_positive   = nm["total_return_pct"] > 0
    sharpe_ok      = nm["sharpe"] > 1.0

    if not cointegrated:
        print(f"\n  ⛔  AVVERTIMENTO STATISTICO")
        print(f"     La coppia NON è cointegrata (p-value = {coint_pval:.4f}).")
        print(f"     I risultati del backtest NON sono statisticamente fondati.")

    if gross_positive and net_positive:
        emoji   = "✅"
        verdict = "PROFITTEVOLE ANCHE AL NETTO DI TUTTI I COSTI"
        extra   = ""
    elif gross_positive and not net_positive:
        emoji   = "❌"
        verdict = "LORDO POSITIVO, MA IN PERDITA AL NETTO DEI COSTI"
        extra   = ("I costi (commissioni + slippage + borrow + tasse) "
                   "trasformano il profitto lordo in una perdita netta.\n"
                   "     Questo è il risultato onesto e realistico.")
    else:
        emoji   = "❌"
        verdict = "IN PERDITA SIA AL LORDO CHE AL NETTO"
        extra   = "La strategia non funziona su questo dataset nel periodo selezionato."

    print(f"\n  {emoji}  {verdict}\n")
    print(f"  Rendimento netto:    {nm['total_return_pct']:+.2f}%  "
          f"({nm['final_capital']:,.0f}€ → finale, da {CAPITAL:,.0f}€)")
    print(f"  Rendimento lordo:    {gm['total_return_pct']:+.2f}%")
    print(f"  Sharpe netto (ann):  {nm['sharpe']:.3f}  "
          f"({'≥ 1.0: buono' if sharpe_ok else '< 1.0: basso / non investibile'})")
    print(f"  Max drawdown netto:  {nm['max_drawdown_pct']:.2f}%")

    if extra:
        print(f"\n  {extra}")

    if not net_positive or not sharpe_ok:
        print(f"\n  Possibili azioni correttive:")
        print(f"    1. Scegli una coppia con p-value di cointegrazione < 0.01")
        print(f"    2. Aumenta ENTRY_ZSCORE (meno trade, segnali più forti)")
        print(f"    3. Riduce le commissioni (broker con fee inferiori)")
        print(f"    4. Verifica se il regime di mercato è cambiato nel periodo")
    print()


# ==============================================================================
# 7. GRAFICI
# ==============================================================================

def plot_results(data_z: pd.DataFrame, equity_gross: pd.Series,
                 equity_net: pd.Series, trades_df: pd.DataFrame,
                 ticker_a: str, ticker_b: str) -> str:
    """
    Genera tre pannelli sovrapposti:
      1. Prezzi normalizzati (base 100) dei due titoli
      2. Z-score rolling con soglie di trading e segnali di entrata/uscita
      3. Equity curve lorda vs netta con drawdown in sfondo

    Salva il grafico su file e restituisce il path.
    """
    try:
        matplotlib.use("Agg")  # compatibile con ambienti headless
    except Exception:
        pass

    fig = plt.figure(figsize=(16, 13))
    fig.suptitle(
        f"Pairs Trading Backtest: {ticker_a} vs {ticker_b}\n"
        f"Finestra: {ZSCORE_WINDOW}gg  |  Entry: ±{ENTRY_ZSCORE}  |  "
        f"Exit: ±{EXIT_ZSCORE}  |  Stop: ±{STOP_LOSS_Z}  |  "
        f"Capitale: {CAPITAL:,.0f}€",
        fontsize=12, fontweight="bold", y=0.98
    )

    gs   = GridSpec(3, 1, figure=fig, hspace=0.50)
    plot = data_z.dropna(subset=["zscore"]).copy()

    colors = {"A": "#1f77b4", "B": "#ff7f0e",
              "gross": "#2196F3", "net": "#f44336",
              "stop": "#8B0000", "target": "#2e7d32"}

    # ── Pannello 1: Prezzi normalizzati ──────────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    na  = plot["A"] / plot["A"].iloc[0] * 100
    nb  = plot["B"] / plot["B"].iloc[0] * 100
    ax1.plot(plot.index, na, label=ticker_a, color=colors["A"], linewidth=1.5)
    ax1.plot(plot.index, nb, label=ticker_b, color=colors["B"], linewidth=1.5)
    ax1.axhline(100, color="gray", linestyle=":", linewidth=0.8, alpha=0.6)
    ax1.set_title("Prezzi normalizzati (base 100)", fontsize=10)
    ax1.set_ylabel("Prezzo norm.")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.25)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # ── Pannello 2: Z-score ──────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax2.plot(plot.index, plot["zscore"], color="#2ca02c",
             linewidth=0.9, label="Z-score", zorder=3)

    # Zone colorizzate
    ax2.axhspan( ENTRY_ZSCORE,  STOP_LOSS_Z + 0.5, alpha=0.07, color="red",
                label=f"Short A  [+{ENTRY_ZSCORE}, +{STOP_LOSS_Z}]")
    ax2.axhspan(-STOP_LOSS_Z - 0.5, -ENTRY_ZSCORE, alpha=0.07, color="blue",
                label=f"Long A  [-{STOP_LOSS_Z}, -{ENTRY_ZSCORE}]")

    for lvl, col, ls, lw in [
        ( ENTRY_ZSCORE, "red",      "--", 0.9),
        (-ENTRY_ZSCORE, "blue",     "--", 0.9),
        ( EXIT_ZSCORE,  "green",    ":",  0.8),
        (-EXIT_ZSCORE,  "green",    ":",  0.8),
        ( STOP_LOSS_Z,  "darkred",  "-.", 0.9),
        (-STOP_LOSS_Z,  "darkblue", "-.", 0.9),
    ]:
        ax2.axhline(lvl, color=col, linestyle=ls, alpha=0.65, linewidth=lw)
    ax2.axhline(0, color="black", linewidth=0.7, alpha=0.4)

    # Segnali di entrata e uscita
    if not trades_df.empty:
        for _, t in trades_df.iterrows():
            if pd.notna(t["entry_date"]):
                ed = t["entry_date"]
                if ed in plot.index:
                    zv = plot.loc[ed, "zscore"]
                    c  = colors["A"] if "long_A" in t["direction"] else colors["B"]
                    ax2.scatter(ed, zv, marker="^", color=c, s=55, zorder=5, alpha=0.85)
            if pd.notna(t["exit_date"]):
                ex_d = t["exit_date"]
                if ex_d in plot.index:
                    zv = plot.loc[ex_d, "zscore"]
                    c  = colors["target"] if t["exit_reason"] == "target" else colors["stop"]
                    ax2.scatter(ex_d, zv, marker="v", color=c, s=55, zorder=5, alpha=0.85)

    ax2.set_title("Z-score rolling dello spread (nessun look-ahead bias)", fontsize=10)
    ax2.set_ylabel("Z-score")
    ax2.legend(loc="upper right", fontsize=7.5, ncol=2)
    ax2.grid(True, alpha=0.25)

    # ── Pannello 3: Equity curve ─────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[2], sharex=ax1)

    ax3.plot(equity_gross.index, equity_gross,
             label="Equity LORDA",  color=colors["gross"], linewidth=1.5)
    ax3.plot(equity_net.index,   equity_net,
             label="Equity NETTA (costi + tasse IT 26%)",
             color=colors["net"],   linewidth=1.5, linestyle="--")
    ax3.axhline(CAPITAL, color="gray", linestyle=":", linewidth=1.0,
                alpha=0.6, label=f"Capitale iniziale ({CAPITAL:,.0f}€)")

    # Evidenzia l'impatto dei costi (area tra le due curve)
    common = equity_gross.index.intersection(equity_net.index)
    if len(common) > 1:
        ax3.fill_between(common, equity_gross.loc[common], equity_net.loc[common],
                         alpha=0.12, color="orange", label="Impatto costi totali")

    # Drawdown netto in secondario
    cummax_n = equity_net.cummax()
    dd_net   = (equity_net - cummax_n) / cummax_n * 100
    ax3b = ax3.twinx()
    ax3b.fill_between(equity_net.index, dd_net, 0,
                      alpha=0.10, color="red", label="Drawdown netto")
    ax3b.set_ylabel("Drawdown (%)", color="#c62828", fontsize=8)
    ax3b.tick_params(axis="y", labelcolor="#c62828", labelsize=7)
    lo = dd_net.min()
    ax3b.set_ylim(lo * 3 if lo < 0 else -5, 5)
    ax3b.spines["right"].set_color("#c62828")

    ax3.set_title("Equity Curve: Lorda vs Netta", fontsize=10)
    ax3.set_ylabel("Capitale (€)")
    ax3.legend(loc="upper left", fontsize=8)
    ax3.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"{x:,.0f}€"))
    ax3.grid(True, alpha=0.25)

    plt.tight_layout()

    outfile = f"backtest_{ticker_a}_{ticker_b}.png"
    plt.savefig(outfile, dpi=150, bbox_inches="tight")
    print(f"\n  📊 Grafico salvato: {outfile}")
    try:
        plt.show()
    except Exception:
        pass
    plt.close()
    return outfile


# ==============================================================================
# 8. ENTRY POINT PRINCIPALE
# ==============================================================================

def run_full_backtest(ticker_a: str = TICKER_A,
                      ticker_b: str = TICKER_B,
                      start: str = START_DATE,
                      end: str   = END_DATE) -> dict:
    """
    Esegue il backtest completo e restituisce un dizionario con:
      trades, equity_gross, equity_net, metrics_gross, metrics_net,
      stat_results, data (con z-score).

    Può essere importata: from pairs_trading_backtest import run_full_backtest
    """
    print(f"\n{'█'*62}")
    print(f"  PAIRS TRADING BACKTEST")
    print(f"  {ticker_a} / {ticker_b}  |  {start} → {end}")
    print(f"  Capitale: {CAPITAL:,.0f}€  |  Finestra z-score: {ZSCORE_WINDOW}gg")
    print(f"  Entry: ±{ENTRY_ZSCORE}  |  Exit: ±{EXIT_ZSCORE}  |  Stop: ±{STOP_LOSS_Z}")
    print(f"{'█'*62}")

    # 1. Dati
    try:
        df = download_prices(ticker_a, ticker_b, start, end)
    except ValueError as e:
        print(f"\n❌  Errore nel download dei dati: {e}")
        return {}

    # 2. Analisi statistica
    stat_res = statistical_analysis(df)

    # 3. Z-score rolling (no look-ahead bias)
    print(f"\n  Calcolo z-score rolling (finestra={ZSCORE_WINDOW}gg)...", end=" ", flush=True)
    df_z = compute_spread_and_zscore(df, window=ZSCORE_WINDOW)
    print("✓")

    # 4. Backtest
    print(f"  Esecuzione backtest...", end=" ", flush=True)
    bt = run_backtest(df_z)
    print("✓")

    trades_df    = bt["trades"]
    equity_gross = bt["equity_gross"]
    equity_net   = bt["equity_net"]

    if trades_df.empty:
        print("\n⚠  Nessun trade eseguito nel periodo.")
        print(f"   Suggerimento: riduci ENTRY_ZSCORE (attuale: {ENTRY_ZSCORE}) "
              f"o allarga il periodo.")
        return {}

    print(f"  Trade eseguiti: {len(trades_df)}")

    # 5. Metriche
    # Per le metriche lorde usiamo pnl_gross come colonna PnL
    trades_gross = trades_df.copy()
    trades_gross["pnl_gross_adj"] = (
        trades_gross["pnl_gross"]
        - trades_gross["open_costs"]
        - trades_gross["close_costs"]
        - trades_gross["borrow_cost"]
    )
    gm = compute_metrics(equity_gross, trades_gross, pnl_col="pnl_gross_adj")
    nm = compute_metrics(equity_net,   trades_df,    pnl_col="pnl_net")

    # 6. Report testuale
    print_results(gm, nm, trades_df, stat_res)

    # 7. Grafici
    plot_results(df_z, equity_gross, equity_net, trades_df, ticker_a, ticker_b)

    return {
        "trades":        trades_df,
        "equity_gross":  equity_gross,
        "equity_net":    equity_net,
        "metrics_gross": gm,
        "metrics_net":   nm,
        "stat_results":  stat_res,
        "data":          df_z,
    }


# ==============================================================================
# COMMAND LINE INTERFACE
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Backtest strategia pairs trading (mean-reversion) con costi reali",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
Esempi:
  python pairs_trading_backtest.py
  python pairs_trading_backtest.py --ticker_a UCG.MI --ticker_b ISP.MI --start 2019-01-01 --end 2024-12-31
  python pairs_trading_backtest.py --ticker_a GLD --ticker_b SLV --start 2015-01-01
        """
    )
    parser.add_argument("--ticker_a", default=TICKER_A,
                        help=f"Primo ticker (default: {TICKER_A})")
    parser.add_argument("--ticker_b", default=TICKER_B,
                        help=f"Secondo ticker (default: {TICKER_B})")
    parser.add_argument("--start", default=START_DATE,
                        help=f"Data inizio YYYY-MM-DD (default: {START_DATE})")
    parser.add_argument("--end", default=END_DATE,
                        help=f"Data fine YYYY-MM-DD (default: {END_DATE})")
    args = parser.parse_args()

    run_full_backtest(
        ticker_a=args.ticker_a,
        ticker_b=args.ticker_b,
        start=args.start,
        end=args.end,
    )
