# ============================================================
# SCREENER SAHAM IDX — TELEGRAM BOT
# Deploy di Railway. Ketik /start untuk jalankan screener.
# ============================================================
# SETUP:
# 1. Buat bot di @BotFather → dapat TOKEN
# 2. Buat Google Service Account → download JSON key
# 3. Share Google Sheets ke email service account
# 4. Set environment variables di Railway:
#    - TELEGRAM_TOKEN
#    - SPREADSHEET_ID
#    - GOOGLE_CREDENTIALS (isi dengan isi JSON key, satu baris)
#    SPREADSHEET_ID & GOOGLE_CREDENTIALS sekarang OPSIONAL: kalau kosong
#    atau tidak valid, bot tetap jalan dan hasil hanya dikirim ke Telegram.
# ============================================================

import os
import json
import asyncio
import numpy as np
import pandas as pd
import yfinance as yf
import gspread

from google.oauth2.service_account import Credentials
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes
from datetime import datetime, timezone, timedelta

# ── KONFIGURASI ─────────────────────────────────────────────
TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
SPREADSHEET_ID = os.environ.get("SPREADSHEET_ID", "").strip()
WIB            = timezone(timedelta(hours=7))
SHEET_HASIL    = "Hasil Screener"
SHEET_SWING    = "Hasil Swing"
HISTORY_PERIOD = "5y"   # cukup panjang untuk MA200 + backtest golden cross

def _load_google_creds():
    raw = os.environ.get("GOOGLE_CREDENTIALS", "").strip()
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"GOOGLE_CREDENTIALS tidak valid, Sheets dimatikan: {e}")
        return None

GOOGLE_CREDS   = _load_google_creds()
SHEETS_ENABLED = bool(SPREADSHEET_ID and GOOGLE_CREDS)

# ── GOOGLE SHEETS ───────────────────────────────────────────
def get_sheets_client():
    scopes = ["https://www.googleapis.com/auth/spreadsheets"]
    creds  = Credentials.from_service_account_info(GOOGLE_CREDS, scopes=scopes)
    return gspread.authorize(creds)

# ── HELPER ──────────────────────────────────────────────────
def get_ohlcv(ticker, period=HISTORY_PERIOD):
    try:
        df = yf.download(f"{ticker}.JK", period=period, interval="1d",
                         progress=False, auto_adjust=True)
        if df.empty or len(df) < 10: return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[['Open','High','Low','Close','Volume']].copy()
        df.dropna(inplace=True)
        df.reset_index(drop=True, inplace=True)
        return add_indicators(df)
    except Exception as e:
        print(f"Gagal ambil data {ticker}: {e}")
        return None

def add_indicators(df):
    # Stochastic slow (14, 3, 3)
    low14  = df['Low'].rolling(14).min()
    high14 = df['High'].rolling(14).max()
    rng    = (high14 - low14).replace(0, np.nan)
    raw_k  = 100 * (df['Close'] - low14) / rng
    df['StochK'] = raw_k.rolling(3).mean()
    df['StochD'] = df['StochK'].rolling(3).mean()
    # Moving average untuk golden cross
    df['MA50']  = df['Close'].rolling(50).mean()
    df['MA200'] = df['Close'].rolling(200).mean()
    # MACD (12, 26, 9)
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD']       = ema12 - ema26
    df['MACDSignal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    return df

def vol_ma(df, i, w):
    return df['Volume'].iloc[max(0,i-w):i].mean()

def close_range_pct(df, i):
    h,l,c = df['High'].iloc[i], df['Low'].iloc[i], df['Close'].iloc[i]
    return (c-l)/(h-l) if (h-l)>0 else 0

def stoch_oversold_cross(df, i, level=20):
    # %K memotong ke atas %D saat keduanya masih di zona oversold
    k0, d0 = df['StochK'].iloc[i-1], df['StochD'].iloc[i-1]
    k1, d1 = df['StochK'].iloc[i],   df['StochD'].iloc[i]
    if any(pd.isna(x) for x in (k0, d0, k1, d1)): return False
    return k0 <= d0 and k1 > d1 and k0 < level and d0 < level

def golden_cross(df, i):
    # MA50 memotong ke atas MA200
    a0, b0 = df['MA50'].iloc[i-1], df['MA200'].iloc[i-1]
    a1, b1 = df['MA50'].iloc[i],   df['MA200'].iloc[i]
    if any(pd.isna(x) for x in (a0, b0, a1, b1)): return False
    return a0 <= b0 and a1 > b1

def buy_on_weakness(df, i):
    # Tren naik (MA50 di atas MA200) + MACD di atas 0
    # + pemicu: Stochastic cross up dari zona oversold
    ma50, ma200, macd = df['MA50'].iloc[i], df['MA200'].iloc[i], df['MACD'].iloc[i]
    if any(pd.isna(x) for x in (ma50, ma200, macd)): return False
    return ma50 > ma200 and macd > 0 and stoch_oversold_cross(df, i)

def max_high_ahead(df, i, n):
    # harga tertinggi dalam n hari bursa setelah hari sinyal
    return df['High'].iloc[i+1:i+1+n].max()

# ── STRATEGI MOMENTUM HARIAN (/start) ─────────────────────
# Format: nama: (kondisi_sinyal, target_sukses, horizon_hari, minimal_sampel)
# horizon = berapa hari ke depan yang dibutuhkan target (0 = hari yang sama)
STRATEGIES = {
    "BSJP": (
        lambda df,i: i>=1 and df['High'].iloc[i]>=df['Close'].iloc[i-1]*1.10,
        lambda df,i: i+1<len(df) and df['High'].iloc[i+1]>=df['Close'].iloc[i]*1.02,
        1, 5
    ),
    "Gap Open": (
        lambda df,i: i>=1 and df['Open'].iloc[i]>=df['Close'].iloc[i-1]*1.05,
        lambda df,i: df['High'].iloc[i]>=df['Open'].iloc[i]*1.10,
        0, 5
    ),
    "ARA Hunter": (
        lambda df,i: i>=200 and df['Volume'].iloc[i]>=2*vol_ma(df,i,200) and
                     0<=(df['Close'].iloc[i]/df['Close'].iloc[i-1]-1)*100<=3,
        lambda df,i: i+1<len(df) and df['High'].iloc[i+1]>=df['Close'].iloc[i]*1.10,
        1, 5
    ),
    "Open Low Momentum": (
        lambda df,i: i>=20 and
                     abs(df['Open'].iloc[i]-df['Low'].iloc[i])/df['Low'].iloc[i]<0.002 and
                     df['Volume'].iloc[i]>=vol_ma(df,i,20),
        lambda df,i: df['Close'].iloc[i]>=df['Open'].iloc[i]*1.05,
        0, 5
    ),
    "Close Near High": (
        lambda df,i: close_range_pct(df,i)>=0.90,
        lambda df,i: i+1<len(df) and df['High'].iloc[i+1]>=df['Close'].iloc[i]*1.05,
        1, 5
    ),
    "Volume Breakout": (
        lambda df,i: i>=20 and df['Volume'].iloc[i]>=3*vol_ma(df,i,20),
        lambda df,i: i+1<len(df) and df['High'].iloc[i+1]>=df['Close'].iloc[i]*1.07,
        1, 5
    ),
    "Shakeout Reversal": (
        lambda df,i: i>=1 and df['Low'].iloc[i]<df['Low'].iloc[i-1] and
                     df['Close'].iloc[i]>df['Close'].iloc[i-1],
        lambda df,i: i+1<len(df) and df['High'].iloc[i+1]>=df['Close'].iloc[i]*1.05,
        1, 5
    ),
    "Range Compression": (
        lambda df,i: i>=20 and
                     (df['High'].iloc[i]-df['Low'].iloc[i]) <=
                     0.5*np.mean([df['High'].iloc[j]-df['Low'].iloc[j]
                                  for j in range(max(0,i-20),i)]) and
                     df['Volume'].iloc[i]>=1.5*vol_ma(df,i,20),
        lambda df,i: i+1<len(df) and df['High'].iloc[i+1]>=df['Close'].iloc[i]*1.07,
        1, 5
    ),
}

# ── STRATEGI SWING (/swing) ─────────────────────────────────
# Memeriksa seluruh LQ45 tanpa filter momentum, karena saham yang
# sedang koreksi justru tidak lolos filter "naik 3% + volume 2x".
SWING_STRATEGIES = {
    # Sinyal: Stochastic (14,3,3) %K cross up %D di bawah 20.
    # Sukses: high dalam 5 hari bursa ke depan >= close sinyal +5%.
    "Stoch Oversold": (
        lambda df,i: i>=1 and stoch_oversold_cross(df,i),
        lambda df,i: max_high_ahead(df,i,5)>=df['Close'].iloc[i]*1.05,
        5, 5
    ),
    # Sinyal: MA50 cross up MA200.
    # Sukses: high dalam 20 hari bursa ke depan >= close sinyal +10%.
    # Golden cross jarang terjadi, jadi minimal sampel diturunkan ke 2.
    "Golden Cross": (
        lambda df,i: i>=1 and golden_cross(df,i),
        lambda df,i: max_high_ahead(df,i,20)>=df['Close'].iloc[i]*1.10,
        20, 2
    ),
    # Sinyal: MA50 > MA200 (tren naik) + MACD > 0 + Stochastic cross up
    #         dari bawah 20 (koreksi selesai, mulai berbalik).
    # Sukses: high dalam 10 hari bursa ke depan >= close sinyal +7%.
    "Buy on Weakness": (
        lambda df,i: i>=1 and buy_on_weakness(df,i),
        lambda df,i: max_high_ahead(df,i,10)>=df['Close'].iloc[i]*1.07,
        10, 3
    ),
}

def backtest(df, cond_fn, target_fn, horizon=1):
    # hanya hitung sinyal yang sudah punya cukup data ke depan
    hits = success = 0
    for i in range(200, len(df)-max(horizon,1)):
        try:
            if cond_fn(df,i):
                hits += 1
                if target_fn(df,i): success += 1
        except: continue
    return hits, success, round(success/hits*100,1) if hits>0 else 0

def check_today(df, cond_fn):
    try: return cond_fn(df, len(df)-1)
    except Exception: return False

# ── AUTO TICKER ─────────────────────────────────────────────
LQ45 = [
    "AALI","ADRO","AKRA","AMRT","ANTM","ARTO","ASII","BBCA","BBNI","BBRI",
    "BBTN","BMRI","BRIS","BRMS","BUKA","CPIN","EMTK","ESSA","EXCL","GGRM",
    "GOTO","HRUM","ICBP","INCO","INDF","INKP","INTP","ISAT","ITMG","JPFA",
    "KLBF","MAPI","MBMA","MDKA","MEDC","MIKA","MNCN","PGEO","PGAS","PTBA",
    "PTPP","SMGR","TBIG","TLKM","TOWR","TPIA","UNTR","UNVR","WSKT","ACES"
]

def build_ticker_list():
    qualified = []
    for ticker in LQ45:
        try:
            df = get_ohlcv(ticker, "1mo")
            if df is None or len(df) < 5: continue
            vol_today = df['Volume'].iloc[-1]
            vol_avg   = df['Volume'].iloc[-21:-1].mean()
            if vol_avg > 0 and vol_today >= 2 * vol_avg:
                qualified.append(ticker)
        except: continue
    # filter gainers >= 3%
    gainers = []
    for ticker in qualified:
        try:
            df = get_ohlcv(ticker, "1mo")
            if df is None or len(df) < 2: continue
            gain = (df['Close'].iloc[-1]/df['Close'].iloc[-2]-1)*100
            if gain >= 3.0: gainers.append(ticker)
        except: continue
    if len(gainers) >= 5: return gainers
    if len(qualified) > 0: return qualified
    return LQ45

# ── CORE SCREENER ────────────────────────────────────────────
def run_screener():
    # Momentum harian: universe hasil filter volume & gainer
    return screen(build_ticker_list(), STRATEGIES, SHEET_HASIL)

def run_swing():
    # Swing: seluruh LQ45 tanpa filter momentum
    return screen(LQ45, SWING_STRATEGIES, SHEET_SWING)

def screen(tickers, strategies, sheet_name):
    results = []

    for ticker in tickers:
        df = get_ohlcv(ticker)
        if df is None: continue
        for name, (cond, target, horizon, min_sample) in strategies.items():
            if check_today(df, cond):
                hits, success, wr = backtest(df, cond, target, horizon)
                if hits >= min_sample:
                    results.append({
                        'Ticker'  : ticker,
                        'Strategi': name,
                        'Win Rate': wr,
                        'Hit'     : success,
                        'Sample'  : hits,
                        'Close'   : round(float(df['Close'].iloc[-1])),
                        'Tanggal' : datetime.now(WIB).strftime('%d/%m/%Y'),
                    })

    df_result = pd.DataFrame(results)
    if not df_result.empty:
        df_result = df_result.sort_values('Win Rate', ascending=False)

    # Simpan ke Sheets (opsional)
    if SHEETS_ENABLED:
        save_to_sheets(df_result, sheet_name)

    return df_result, tickers

def save_to_sheets(df_result, sheet_name):
    try:
        gc = get_sheets_client()
        sh = gc.open_by_key(SPREADSHEET_ID)
        try:
            ws = sh.worksheet(sheet_name)
            ws.clear()
        except:
            ws = sh.add_worksheet(title=sheet_name, rows=500, cols=10)

        if df_result.empty:
            ws.update(range_name='A1', values=[["Tidak ada sinyal hari ini."]])
        else:
            out = df_result.copy()
            out['Win Rate'] = out['Win Rate'].map(lambda x: f"{x}%")
            ws.update(range_name='A1',
                      values=[list(out.columns)] + out.values.tolist())
            ws.format('A1:G1', {'textFormat': {'bold': True}})
    except Exception as e:
        print(f"Sheets error: {e}")

# ── FORMAT PESAN TELEGRAM ────────────────────────────────────
def format_message(df_result, tickers, title="Screener IDX"):
    tanggal = datetime.now(WIB).strftime('%d %b %Y %H:%M WIB')
    msg = f"📊 *{title} — {tanggal}*\n"
    msg += f"Universe: {len(tickers)} saham\n\n"

    if df_result.empty:
        msg += "📭 Tidak ada sinyal hari ini."
        return msg

    for _, row in df_result.iterrows():
        msg += f"*{row['Ticker']}* — {row['Strategi']}\n"
        msg += f"  Close: {row['Close']:,}\n".replace(",", ".")
        msg += f"  Win Rate: {row['Win Rate']}% ({row['Hit']}/{row['Sample']})\n\n"

    if SHEETS_ENABLED:
        msg += f"📝 Detail → [Buka Sheets](https://docs.google.com/spreadsheets/d/{SPREADSHEET_ID})"
    return msg

def split_message(msg, limit=4000):
    # Telegram menolak pesan > 4096 karakter; potong per blok saham
    chunks, cur = [], ""
    for block in msg.split("\n\n"):
        if cur and len(cur) + len(block) + 2 > limit:
            chunks.append(cur)
            cur = block
        else:
            cur = f"{cur}\n\n{block}" if cur else block
    if cur: chunks.append(cur)
    return chunks

# ── TELEGRAM HANDLER ────────────────────────────────────────
async def _run_and_reply(update, job, title, wait_msg):
    await update.message.reply_text(wait_msg)
    try:
        loop = asyncio.get_running_loop()
        df_result, tickers = await loop.run_in_executor(None, job)
        msg = format_message(df_result, tickers, title)
        for chunk in split_message(msg):
            await update.message.reply_text(chunk, parse_mode="Markdown",
                                            disable_web_page_preview=True)
    except Exception as e:
        await update.message.reply_text(f"❌ Error: {str(e)}")

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await _run_and_reply(update, run_screener, "Momentum Harian",
                         "⏳ Screener momentum sedang jalan... (~3-5 menit)")

async def swing(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await _run_and_reply(update, run_swing, "Swing",
                         "⏳ Screener swing sedang jalan... (~3-5 menit)")

async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "/start — screener momentum harian (target 1 hari)\n"
        "/swing — screener swing: Stoch Oversold, Golden Cross, "
        "Buy on Weakness (target 5–20 hari)\n"
        "/help  — tampilkan bantuan ini"
    )

# ── MAIN ────────────────────────────────────────────────────
if __name__ == "__main__":
    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("swing", swing))
    app.add_handler(CommandHandler("help", help_cmd))
    print("🤖 Bot aktif...")
    app.run_polling()
