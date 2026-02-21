"""
daily_screener.py
=================
毎日の自動スクリーニングランナー。
Windowsタスクスケジューラから呼び出される。

実行結果:
  - results/YYYY-MM-DD.md  (Markdownレポート)
  - results/history.csv    (累積CSVログ)
  - results/screener.log   (実行ログ)
  - メール送信 (email_config.json が設定済みの場合)

Usage:
  python daily_screener.py
"""

import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import warnings
warnings.filterwarnings("ignore")

import json
import smtplib
import pandas as pd
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from screener import (
    screen_ticker, STATIC_UNIVERSE, NASDAQ100_STATIC,
    get_sp500_tickers, get_nasdaq100_tickers,
)

# ─── Config ───────────────────────────────────────────────────────────────────
RESULTS_DIR    = os.path.join(SCRIPT_DIR, "results")
HISTORY_CSV    = os.path.join(RESULTS_DIR, "history.csv")
EMAIL_CFG_PATH = os.path.join(SCRIPT_DIR, "email_config.json")


# ─── Helpers ──────────────────────────────────────────────────────────────────

def get_target_date() -> pd.Timestamp:
    """Return the most recent US trading day."""
    try:
        now = pd.Timestamp.now(tz="US/Eastern").normalize().tz_localize(None)
    except Exception:
        now = pd.Timestamp.now().normalize()
    candidate = now - pd.Timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate -= pd.Timedelta(days=1)
    return candidate


def build_universe() -> list:
    """Build stock universe: NASDAQ100 (always) + S&P500 (Wikipedia or static fallback)."""
    # Always include the full Nasdaq-100
    combined = set(NASDAQ100_STATIC)

    # Try to get S&P500 from Wikipedia; fall back to STATIC_UNIVERSE
    sp500 = get_sp500_tickers()
    ndaq  = get_nasdaq100_tickers()   # live fetch (may add updated members)
    combined |= set(sp500) | set(ndaq)

    if len(combined) < 150:           # if live fetches mostly failed
        combined |= set(STATIC_UNIVERSE)

    return sorted(combined)


def run_screener(universe: list, target_date: pd.Timestamp) -> pd.DataFrame:
    """Run the full screener and return a DataFrame of matches."""
    results = []
    total = len(universe)
    print(f"Scanning {total} tickers for {target_date.date()} ...", flush=True)
    for i, ticker in enumerate(universe, 1):
        hit = screen_ticker(ticker, target_date)
        if hit:
            results.append(hit)
            print(f"  [{i:3d}/{total}] MATCH: {ticker}", flush=True)
    if results:
        return pd.DataFrame(results).sort_values("Ticker").reset_index(drop=True)
    return pd.DataFrame(columns=["Ticker", "Date", "Price (USD)", "LRC Bull", "UT Buy"])


def save_markdown(df: pd.DataFrame, target_date: pd.Timestamp, out_path: str) -> str:
    """Save results as a Markdown report and return the content."""
    date_str = target_date.strftime("%Y-%m-%d")
    lines = [
        f"# US Stock Screener - {date_str}",
        "",
        "## Conditions",
        "- **Linear Regression Candles** (Signal=7, LR Length=11): BUY",
        "- **UT Bot Alerts** (Key Value=2, ATR Period=1): BUY",
        "- **Volume** > 10-day average volume",
        "- **Close** > 200-day SMA",
        "",
    ]
    if df.empty:
        lines += ["## Results", "", "> No confluence signals found on this date.", ""]
    else:
        lines += [
            f"## Results ({len(df)} matches)",
            "",
            "| Ticker | Date | Price (USD) | MA200 | Vol/Avg10 | LRC | UT Bot | Vol↑ | MA200↑ |",
            "|:------:|:----:|------------:|------:|----------:|:---:|:------:|:----:|:------:|",
        ]
        for _, row in df.iterrows():
            ma200     = row.get("MA200", "-")
            vol_ratio = row.get("Vol/Avg10", "-")
            ma200_str = f"${ma200:.2f}" if isinstance(ma200, float) else str(ma200)
            vol_str   = f"{vol_ratio:.2f}x" if isinstance(vol_ratio, float) else str(vol_ratio)
            lines.append(
                f"| **{row['Ticker']}** | {row['Date']} | ${row['Price (USD)']:.2f}"
                f" | {ma200_str} | {vol_str}"
                f" | {row['LRC Buy']} | {row['UT Buy']} | {row['Vol>Avg10']} | {row['MA200 Above']} |"
            )
        lines.append("")
    lines += ["---", f"*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*"]

    content = "\n".join(lines)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Report saved: {out_path}")
    return content


def update_history(df: pd.DataFrame):
    """Append results to the cumulative history CSV."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    if os.path.exists(HISTORY_CSV):
        history  = pd.read_csv(HISTORY_CSV)
        combined = pd.concat([history, df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["Ticker", "Date"], keep="last")
    else:
        combined = df
    combined.to_csv(HISTORY_CSV, index=False, encoding="utf-8")
    print(f"History updated: {HISTORY_CSV} ({len(combined)} total records)")


# ─── Email ────────────────────────────────────────────────────────────────────

def build_html_body(df: pd.DataFrame, target_date: pd.Timestamp) -> str:
    """Build a beautiful HTML email body."""
    date_str = target_date.strftime("%Y年%m月%d日")
    gen_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if df.empty:
        body_content = """
        <div style="text-align:center; padding:30px; color:#888;">
          <p style="font-size:18px;">本日は条件を満たすコンフルエンスシグナルは見つかりませんでした。</p>
        </div>
        """
    else:
        rows = ""
        for _, row in df.iterrows():
            vol_ratio = row.get('Vol/Avg10', '-')
            ma200     = row.get('MA200', '-')
            rows += f"""
            <tr>
              <td style="padding:10px 12px; font-weight:bold; font-size:15px; color:#1a1a2e;">{row['Ticker']}</td>
              <td style="padding:10px 12px; color:#444;">{row['Date']}</td>
              <td style="padding:10px 12px; text-align:right; font-weight:bold; color:#1a6b3c;">${row['Price (USD)']:.2f}</td>
              <td style="padding:10px 12px; text-align:right; color:#555;">${ma200:.2f}</td>
              <td style="padding:10px 12px; text-align:right; color:#555;">{vol_ratio:.2f}x</td>
              <td style="padding:10px 12px; text-align:center; color:#16a34a; font-size:16px;">✓</td>
              <td style="padding:10px 12px; text-align:center; color:#16a34a; font-size:16px;">✓</td>
              <td style="padding:10px 12px; text-align:center; color:#16a34a; font-size:16px;">✓</td>
              <td style="padding:10px 12px; text-align:center; color:#16a34a; font-size:16px;">✓</td>
            </tr>
            """
        body_content = f"""
        <table style="width:100%; border-collapse:collapse; font-family:'Helvetica Neue',Arial,sans-serif; font-size:13px;">
          <thead>
            <tr style="background:#1a1a2e; color:white;">
              <th style="padding:10px 12px; text-align:left;">Ticker</th>
              <th style="padding:10px 12px; text-align:left;">Date</th>
              <th style="padding:10px 12px; text-align:right;">Price</th>
              <th style="padding:10px 12px; text-align:right;">MA200</th>
              <th style="padding:10px 12px; text-align:right;">Vol/Avg10</th>
              <th style="padding:10px 12px; text-align:center;">LRC</th>
              <th style="padding:10px 12px; text-align:center;">UT Bot</th>
              <th style="padding:10px 12px; text-align:center;">Vol↑</th>
              <th style="padding:10px 12px; text-align:center;">MA200↑</th>
            </tr>
          </thead>
          <tbody>
            {rows}
          </tbody>
        </table>
        """

    match_count = len(df)
    badge_color = "#16a34a" if match_count > 0 else "#6b7280"
    badge_text  = f"{match_count} Signal{'s' if match_count != 1 else ''}" if match_count > 0 else "No Signals"

    return f"""<!DOCTYPE html>
<html>
<head><meta charset="utf-8"></head>
<body style="margin:0; padding:0; background:#f0f2f5; font-family:'Helvetica Neue',Arial,sans-serif;">
  <div style="max-width:720px; margin:32px auto; background:#ffffff; border-radius:12px;
              box-shadow:0 4px 20px rgba(0,0,0,0.08); overflow:hidden;">

    <!-- Header -->
    <div style="background:linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
                padding:32px 32px 24px; text-align:center;">
      <p style="margin:0 0 6px; color:#a0aec0; font-size:12px; letter-spacing:2px; text-transform:uppercase;">
        US Stock Screener
      </p>
      <h1 style="margin:0 0 10px; color:#ffffff; font-size:28px; font-weight:700;">
        Confluence Signals
      </h1>
      <p style="margin:0; color:#90cdf4; font-size:16px;">{date_str}</p>
      <div style="display:inline-block; margin-top:14px; padding:6px 18px;
                  background:{badge_color}; border-radius:20px; color:white;
                  font-size:14px; font-weight:600;">
        {badge_text}
      </div>
    </div>

    <!-- Conditions -->
    <div style="background:#f8fafc; padding:14px 32px; border-bottom:1px solid #e2e8f0;">
      <p style="margin:0; font-size:12px; color:#64748b; line-height:1.8;">
        <strong>Conditions:</strong><br>
        ① LRC (Signal=7, LR=11) BUY &nbsp;
        ② UT Bot (KV=2, ATR=1) BUY &nbsp;
        ③ Volume &gt; 10-day avg &nbsp;
        ④ Close &gt; 200-day SMA
      </p>
    </div>

    <!-- Results -->
    <div style="padding:24px 32px; overflow-x:auto;">
      {body_content}
    </div>

    <!-- Footer -->
    <div style="background:#f8fafc; padding:16px 32px; text-align:center;
                border-top:1px solid #e2e8f0;">
      <p style="margin:0; color:#94a3b8; font-size:12px;">
        Generated: {gen_time} &nbsp;|&nbsp; US Stock Screener Bot
      </p>
      <p style="margin:6px 0 0; color:#cbd5e1; font-size:11px;">
        ⚠️ This is for informational purposes only. Not financial advice.
      </p>
    </div>
  </div>
</body>
</html>"""


def send_email(df: pd.DataFrame, target_date: pd.Timestamp) -> bool:
    """
    Send the screening results via Gmail SMTP.
    Credentials are read from (in priority order):
      1. Environment variables: GMAIL_APP_PASSWORD, GMAIL_ADDRESS, RECIPIENT_EMAIL
      2. email_config.json
    Returns True on success, False on failure.
    """
    # --- Load credentials ---
    # Priority 1: environment variables (used by GitHub Actions)
    env_password  = os.environ.get("GMAIL_APP_PASSWORD", "")
    env_sender    = os.environ.get("GMAIL_ADDRESS", "")
    env_recipient = os.environ.get("RECIPIENT_EMAIL", "")

    if env_password and env_sender:
        cfg = {
            "smtp_server":      "smtp.gmail.com",
            "smtp_port":        587,
            "sender_email":     env_sender,
            "sender_app_password": env_password,
            "recipient_email":  env_recipient or env_sender,
            "subject_prefix":   "[US Stock Screener]",
        }
        print("[EMAIL] Using environment variable credentials")
    elif os.path.exists(EMAIL_CFG_PATH):
        with open(EMAIL_CFG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        password = cfg.get("sender_app_password", "")
        if not password or password == "YOUR_APP_PASSWORD_HERE":
            print("[EMAIL] App password not configured in email_config.json")
            return False
        print("[EMAIL] Using email_config.json credentials")
    else:
        print("[EMAIL] No credentials found (no env vars, no email_config.json)")
        return False

    date_str    = target_date.strftime("%Y-%m-%d")
    match_count = len(df)
    subject     = (
        f"{cfg['subject_prefix']} {date_str} - "
        f"{match_count} Confluence Signal{'s' if match_count != 1 else ''}"
        if match_count > 0 else
        f"{cfg['subject_prefix']} {date_str} - No Signals Today"
    )

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"]    = cfg["sender_email"]
    msg["To"]      = cfg["recipient_email"]

    # Plain text fallback
    if df.empty:
        plain = f"US Stock Screener - {date_str}\n\nNo confluence signals found today."
    else:
        rows  = "\n".join(
            f"  {r['Ticker']:<8} ${r['Price (USD)']:>8.2f}"
            for _, r in df.iterrows()
        )
        plain = f"US Stock Screener - {date_str}\n\nMatches:\n{rows}"

    msg.attach(MIMEText(plain, "plain", "utf-8"))
    msg.attach(MIMEText(build_html_body(df, target_date), "html", "utf-8"))

    try:
        with smtplib.SMTP(cfg["smtp_server"], cfg["smtp_port"]) as server:
            server.ehlo()
            server.starttls()
            server.login(cfg["sender_email"], password)
            server.sendmail(cfg["sender_email"], cfg["recipient_email"], msg.as_string())
        print(f"[EMAIL] Sent to {cfg['recipient_email']}  subject: {subject}")
        return True
    except Exception as e:
        print(f"[EMAIL] Failed to send: {e}")
        return False


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    target_date = get_target_date()
    date_str    = target_date.strftime("%Y-%m-%d")
    report_path = os.path.join(RESULTS_DIR, f"{date_str}.md")

    print("=" * 60)
    print(" US Stock Screener - Daily Run")
    print(f" Target date : {date_str}")
    print(f" Run time    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    universe = build_universe()
    df = run_screener(universe, target_date)

    print("\n" + "=" * 60)
    print(f"RESULTS: {len(df)} confluence signal(s) on {date_str}")
    print("=" * 60)
    if not df.empty:
        print(df.to_string(index=False))
    else:
        print("No matches found.")

    save_markdown(df, target_date, report_path)
    if not df.empty:
        update_history(df)

    # Send email
    print("\n[EMAIL] Sending report...")
    send_email(df, target_date)

    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
