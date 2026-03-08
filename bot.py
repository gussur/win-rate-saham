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
SPREADSHEET_ID = os.environ["SPREADSHEET_ID"]
GOOGLE_CREDS   = json.loads(os.environ["GOOGLE_CREDENTIALS"])
WIB            = timezone(timedelta(hours=7))
SHEET_HASIL    = "Hasil Screener"

# ── GOOGLE SHEETS ───────────────────────────────────────────
def get_sheets_client():
    scopes = ["https://www.googleapis.com/auth/spreadsheets"]
    creds  = Credentials.from_service_account_info(GOOGLE_CREDS, scopes=scopes)
    return gspread.authorize(creds)

# ── HELPER ──────────────────────────────────────────────────
def get_ohlcv(ticker, days=300):
    try:
        df = yf.download(f"{ticker}.JK", period=f"{days}d", interval="1d",
                         progress=False, auto_adjust=True)
        if df.empty or len(df) < 10: return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[['Open','High','Low','Close','Volume']].copy()
        df.dropna(inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df
    except:
        return None

def vol_ma(df, i, w):
    return df['Volume'].iloc[max(0,i-w):i].mean()

def close_range_pct(df, i):
    h,l,c = df['High'].iloc[i], df['Low'].iloc[i], df['Close'].iloc[i]
    return (c-l)/(h-l) if (h-l)>0 else 0

# ── STRATEGI ────────────────────────────────────────────────
STRATEGIES = {
    "BSJP": (
        lambda df,i: i>=1 and df['High'].iloc[i]>=df['Close'].iloc[i-1]*1.10,
        lambda df,i: i+1<len(df) and df['High'].iloc[i+1]>=df['Close'].iloc[i]*1.02
    ),
    "Gap Open": (
        lambda df,i: i>=1 and df['Open'].iloc[i]>=df['Close'].iloc[i-1]*1.05,
        lambda df,i: df['High'].iloc[i]>=df['Open'].iloc[i]*1.10
    ),
    "ARA Hunter": (
        lambda df,i: i>=200 and df['Volume'].iloc[i]>=2*vol_ma(df,i,200) and
                     0<=(df['Close'].iloc[i]/df['Close'].iloc[i-1]-1)*100<=3,
        lambda df,i: i+1<len(df) and df['High'].iloc[i+1]>=df['Close'].iloc[i]*1.10
    ),
    "Open Low Momentum": (
        lambda df,i: i>=20 and
                     abs(df['Open'].iloc[i]-df['Low'].iloc[i])/df['Low'].iloc[i]<0.002 and
                     df['Volume'].iloc[i]>=vol_ma(df,i,20),
        lambda df,i: df['Close'].iloc[i]>=df['Open'].iloc[i]*1.05
    ),
    "Close Near High": (
        lambda df,i: close_range_pct(df,i)>=0.90,
        lambda df,i: i+1<len(df) and df['High'].iloc[i+1]>=df['Close'].iloc[i]*1.05
    ),
    "Volume Breakout": (
        lambda df,i: i>=20 and df['Volume'].iloc[i]>=3*vol_ma(df,i,20),
        lambda df,i: i+1<len(df) and df['High'].iloc[i+1]>=df['Close'].iloc[i]*1.07
    ),
    "Shakeout Reversal": (
        lambda df,i: i>=1 and df['Low'].iloc[i]<df['Low'].iloc[i-1] and
                     df['Close'].iloc[i]>df['Close'].iloc[i-1],
        lambda df,i: i+1<len(df) and df['High'].iloc[i+1]>=df['Close'].iloc[i]*1.05
    ),
    "Range Compression": (
        lambda df,i: i>=20 and
                     (df['High'].iloc[i]-df['Low'].iloc[i]) <=
                     0.5*np.mean([df['High'].iloc[j]-df['Low'].iloc[j]
                                  for j in range(max(0,i-20),i)]) and
                     df['Volume'].iloc[i]>=1.5*vol_ma(df,i,20),
        lambda df,i: i+1<len(df) and df['High'].iloc[i+1]>=df['Close'].iloc[i]*1.07
    ),
}

def backtest(df, cond_fn, target_fn):
    hits = success = 0
    for i in range(200, len(df)-1):
        try:
            if cond_fn(df,i):
                hits += 1
                if target_fn(df,i): success += 1
        except: continue
    return hits, success, round(success/hits*100,1) if hits>0 else 0

def check_today(df, cond_fn):
    try: return cond_fn(df, len(df)-1)
    except: return False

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
            df = get_ohlcv(ticker, 25)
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
            df = get_ohlcv(ticker, 3)
            if df is None or len(df) < 2: continue
            gain = (df['Close'].iloc[-1]/df['Close'].iloc[-2]-1)*100
            if gain >= 3.0: gainers.append(ticker)
        except: continue
    if len(gainers) >= 5: return gainers
    if len(qualified) > 0: return qualified
    return LQ45

# ── CORE SCREENER ────────────────────────────────────────────
def run_screener():
    tickers = build_ticker_list()
    results = []

    for ticker in tickers:
        df = get_ohlcv(ticker, 300)
        if df is None: continue
        for name, (cond, target) in STRATEGIES.items():
            if check_today(df, cond):
                hits, success, wr = backtest(df, cond, target)
                if hits >= 5:
                    results.append({
                        'Ticker'  : ticker,
                        'Strategi': name,
                        'Win Rate': f"{wr}%",
                        'Hit'     : success,
                        'Sample'  : hits,
                        'Tanggal' : datetime.now(WIB).strftime('%d/%m/%Y'),
                    })

    df_result = pd.DataFrame(results)
    if not df_result.empty:
        df_result = df_result.sort_values('Win Rate', ascending=False)

    # Simpan ke Sheets
    try:
        gc = get_sheets_client()
        sh = gc.open_by_key(SPREADSHEET_ID)
        try:
            ws = sh.worksheet(SHEET_HASIL)
            ws.clear()
        except:
            ws = sh.add_worksheet(title=SHEET_HASIL, rows=500, cols=10)

        if df_result.empty:
            ws.update('A1', [["Tidak ada sinyal hari ini."]])
        else:
            ws.update('A1', [list(df_result.columns)] + df_result.values.tolist())
            ws.format('A1:F1', {'textFormat': {'bold': True}})
    except Exception as e:
        print(f"Sheets error: {e}")

    return df_result, tickers

# ── FORMAT PESAN TELEGRAM ────────────────────────────────────
def format_message(df_result, tickers):
    tanggal = datetime.now(WIB).strftime('%d %b %Y %H:%M WIB')
    msg = f"📊 *Screener IDX — {tanggal}*\n"
    msg += f"Universe: {len(tickers)} saham\n\n"

    if df_result.empty:
        msg += "📭 Tidak ada sinyal hari ini."
        return msg

    for _, row in df_result.iterrows():
        msg += f"*{row['Ticker']}* — {row['Strategi']}\n"
        msg += f"  Win Rate: {row['Win Rate']} ({row['Hit']}/{row['Sample']})\n\n"

    msg += f"📝 Detail → [Buka Sheets](https://docs.google.com/spreadsheets/d/{SPREADSHEET_ID})"
    return msg

# ── TELEGRAM HANDLER ────────────────────────────────────────
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("⏳ Screener sedang jalan... (~3-5 menit)")
    try:
        loop = asyncio.get_event_loop()
        df_result, tickers = await loop.run_in_executor(None, run_screener)
        msg = format_message(df_result, tickers)
        await update.message.reply_text(msg, parse_mode="Markdown")
    except Exception as e:
        await update.message.reply_text(f"❌ Error: {str(e)}")

async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "/start — jalankan screener\n"
        "/help  — tampilkan bantuan ini"
    )

# ── MAIN ────────────────────────────────────────────────────
if __name__ == "__main__":
    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    print("🤖 Bot aktif...")
    app.run_polling()
