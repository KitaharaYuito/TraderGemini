import os
import json
import time
import datetime
import math
import traceback
import re
import requests
import yfinance as yf
import pandas as pd
import google.generativeai as genai
from ta.trend import EMAIndicator, MACD, ADXIndicator
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands, AverageTrueRange

# ==========================================
# 設定読み込みロジック (Config Loader)
# ==========================================
CONFIG_FILE = "config.json"

# デフォルト設定
config = {
    "GEMINI_API_KEY": "",
    "DISCORD_WEBHOOK_URL": "",
    "SYMBOL": "USDJPY=X",
    "INSTRUCTION_FILE": "gemini_instructions.json",
    "MODEL_NAME": "gemini-1.5-flash"
}

# 設定ファイルの読み込みまたは作成
if os.path.exists(CONFIG_FILE):
    try:
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
            user_config = json.load(f)
            config.update(user_config)
    except Exception as e:
        print(f"⚠️ 設定ファイル({CONFIG_FILE})の読み込みに失敗しました: {e}")
else:
    try:
        with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=4, ensure_ascii=False)
        print(f"ℹ️ 新しい設定ファイル {CONFIG_FILE} を作成しました。APIキー等を設定してください。")
    except Exception as e:
        print(f"⚠️ 設定ファイルの作成に失敗しました: {e}")

# 変数への展開
GEMINI_API_KEY = config.get("GEMINI_API_KEY", "")
DISCORD_WEBHOOK_URL = config.get("DISCORD_WEBHOOK_URL", "")
SYMBOL = config.get("SYMBOL", "USDJPY=X")
INSTRUCTION_FILE = config.get("INSTRUCTION_FILE", "gemini_instructions.json")
MODEL_NAME = config.get("MODEL_NAME", "gemini-1.5-flash")

# キーチェック
if not GEMINI_API_KEY:
    print("❌ エラー: GEMINI_API_KEY が設定されていません。config.json を確認してください。")

# ==========================================
# クラス定義: データ管理・AI通信・通知
# ==========================================

class DataManager:
    """市場データの取得とテクニカル計算"""
    def fetch_current_data(self):
        try:
            # yfinanceの仕様変更に対応
            df = yf.download(SYMBOL, period="1d", interval="1m", progress=False, auto_adjust=False)
            if df.empty: return 0, 0, 0
            if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
            
            current = float(df['Close'].iloc[-1])
            high = float(df['High'].tail(60).max()) 
            low = float(df['Low'].tail(60).min())   
            return current, high, low
        except:
            return 0, 0, 0

    def fetch_technical_data(self, interval, period, resample=None):
        try:
            df = yf.download(SYMBOL, interval=interval, period=period, progress=False, auto_adjust=False)
            if df.empty: return "データ取得失敗"
            if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
            if resample:
                logic = {'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last', 'Volume': 'sum'}
                df = df.resample(resample).agg(logic).dropna()
            
            df = df.ffill().bfill()
            close = df['Close']
            df['ATR'] = AverageTrueRange(high=df['High'], low=df['Low'], close=close, window=14).average_true_range()
            df['EMA_20'] = EMAIndicator(close=close, window=20).ema_indicator()
            df['EMA_200'] = EMAIndicator(close=close, window=200).ema_indicator()
            df['RSI'] = RSIIndicator(close=close, window=14).rsi()
            bb = BollingerBands(close=close, window=20, window_dev=2)
            df['BBU'] = bb.bollinger_hband()
            df['BBL'] = bb.bollinger_lband()
            
            macd = MACD(close=close)
            df['MACD_Hist'] = macd.macd_diff()

            text = f"## {interval} (Resample: {resample}) Data (Last 30)\nFormat: [Time, Close, ATR, RSI, MACD_Hist, EMA20, EMA200, BBU, BBL]\n"
            for index, row in df.tail(30).iterrows():
                time_str = index.strftime('%d %H:%M')
                def fmt(val): return f"{val:.2f}" if pd.notnull(val) else "N/A"
                row_str = f"[{time_str}, C:{fmt(row['Close'])}, ATR:{fmt(row['ATR'])}, RSI:{fmt(row['RSI'])}, MACD:{fmt(row['MACD_Hist'])}, E20:{fmt(row['EMA_20'])}, E200:{fmt(row['EMA_200'])}, BBU:{fmt(row['BBU'])}, BBL:{fmt(row['BBL'])}]"
                text += row_str + "\n"
            return text
        except Exception as e:
            return f"Error: {e}"

class InstructionManager:
    """指示ファイルの読み書き"""
    def load(self):
        if not os.path.exists(INSTRUCTION_FILE):
            return {}
        try:
            with open(INSTRUCTION_FILE, 'r', encoding='utf-8') as f:
                content = re.sub(r'//.*', '', f.read().replace('```json', '').replace('```', ''))
                return json.loads(content)
        except:
            return {}

    def save(self, data):
        with open(INSTRUCTION_FILE, 'w', encoding='utf-8') as f:
            clean_data = {}
            for tf, details in data.items():
                # 内部管理用のキーを除外して保存
                clean_data[tf] = {k: v for k, v in details.items() if not k.startswith('_')}
            json.dump(clean_data, f, indent=4, ensure_ascii=False)

    def check_status(self, instructions, current, high, low):
        report = ""
        status_flags = {}
        
        for tf in ["M15", "H1", "H4"]:
            inst = instructions.get(tf, {})
            action = inst.get("action", "STAY").upper()
            entry = inst.get("entry", 0)
            tp = inst.get("tp", 0)
            sl = inst.get("sl", 0)
            conf = inst.get("confidence", 0)
            reason = inst.get("reason", "なし")
            
            current_status = "NONE"
            
            if action in ["BUY", "SELL"]:
                current_status = "RUNNING"
                pips = 0
                status_str = "RUNNING"
                
                try:
                    entry_val = float(entry)
                    if action == "BUY":
                        pips = (current - entry_val) * 100
                        if tp > 0 and high >= tp: 
                            status_str = "✅ TP HIT (利確)"
                            current_status = "TP_HIT"
                        elif sl > 0 and low <= sl: 
                            status_str = "❌ SL HIT (損切り)"
                            current_status = "SL_HIT"
                    elif action == "SELL":
                        pips = (entry_val - current) * 100
                        if tp > 0 and low <= tp: 
                            status_str = "✅ TP HIT (利確)"
                            current_status = "TP_HIT"
                        elif sl > 0 and high >= sl: 
                            status_str = "❌ SL HIT (損切り)"
                            current_status = "SL_HIT"
                except:
                    pass
                
                sign = "+" if pips > 0 else ""
                report += f"- **{tf}**: {action} @ {entry} (Conf:{conf}%) -> {status_str} ({sign}{pips:.1f} pips)\n"
                report += f"  - Last Reason: {reason}\n"
            else:
                report += f"- **{tf}**: {action}\n"
                report += f"  - Last Reason: {reason}\n"
            
            status_flags[tf] = current_status

        return report, status_flags

class BotEngine:
    def __init__(self):
        self.data_mgr = DataManager()
        self.inst_mgr = InstructionManager()
        if GEMINI_API_KEY:
            genai.configure(api_key=GEMINI_API_KEY)
            self.model = genai.GenerativeModel(MODEL_NAME)
        else:
            self.model = None

    def run_analysis(self):
        print(f"\n>>> 分析開始: {datetime.datetime.now().strftime('%H:%M:%S')} <<<")
        
        # 1. データ収集
        current, high, low = self.data_mgr.fetch_current_data()
        
        if current == 0:
            print("⚠️ 市場データ取得失敗。スキップします。")
            return None, 0

        instructions = self.inst_mgr.load()
        status_report, status_flags = self.inst_mgr.check_status(instructions, current, high, low)
        
        print(f"現在価格: {current:.3f}")
        print("ステータス確認:\n" + status_report)

        # 2. テクニカルデータ収集
        tech_m15 = self.data_mgr.fetch_technical_data("15m", "5d")
        tech_h1 = self.data_mgr.fetch_technical_data("1h", "1mo")
        tech_h4 = self.data_mgr.fetch_technical_data("1h", "1mo", resample="4h")
        
        now = datetime.datetime.now()
        now_str = now.strftime('%Y-%m-%d %H:%M')

        # 3. プロンプト作成
        prompt = f"""
あなたは世界最高峰のヘッジファンドで運用実績トップを誇る**AIチーフストラテジスト**です。
あなたの使命は、感情を完全に排除し、提供されたテクニカルデータのみに基づいて、数学的かつ論理的に**最も期待値(Expected Value)の高いトレード判断**を下すことです。
曖昧な分析は不要です。「勝てる確率」と「リスクリワード」のみを重視してください。

### 1. 現在の市場状況 (Input Context)
- Pair: {SYMBOL}
- Current Price: {current:.3f}
- Time: {now_str}
- **Previous Analysis & Status (前回のあなたの分析と結果)**:
{status_report}

### 2. テクニカルデータ (Input Data)
データ形式: [Time, Close, ATR(ボラティリティ), RSI, MACD_Hist, EMA20, EMA200, BBU(ボリンジャー+2σ), BBL(-2σ)]
※ EMA200は長期トレンド、EMA20は短期トレンド、MACDはモメンタム、RSIは過熱感、ATRは適正なSL幅の算出に使用せよ。

{tech_h4}
{tech_h1}
{tech_m15}

### 3. 分析プロトコル (Analysis Protocol) - 以下の手順を厳守せよ
1. **情勢分析（最重要）**:
   - リアルタイムの世界情勢や指標発表を調査し、分析に組み込む
   - 動きが読めない情勢および指標発表であればスルーし、予測できるものであれば根拠を述べてエントリーせよ

2. **コンテキスト分析 (重要)**:
   - **前回の分析内容(Last Reason)**を読み、シナリオ通りに市場が動いているか評価せよ。
   - ただし前回の分析のシナリオが崩れたなら固執せず修正し、修正理由を述べよ。
   - **前回のポジションがSL/TPにかかっていた場合**は、一旦リセットし、新たな気持ちでエントリーチャンスを探せ（無理にポジションを持つ必要はない）。

3. **マルチタイムフレーム分析 (MTF)**:
   - まずH4(4時間足)で環境認識を行う。EMA200より上なら上昇トレンド、下なら下降トレンドと定義する。逆張りは推奨しない。
   - H1でトレンドの継続性を確認する。
   - M15で正確なエントリータイミングを計る。

4. **テクニカル指標の複合判断**:
   - **ダウ理論**: 高値・安値の切り上げ/切り下げを確認せよ。
   - **ボリンジャーバンド**: バンドウォーク(±2σ沿いの推移)中は、RSIが買われすぎであっても逆張りをしてはならない。バンドがスクイーズ(収縮)しているときはブレイクを警戒せよ。
   - **RSI & MACD**: RSIのダイバージェンス（価格更新なのにRSI未更新）は反転の予兆として扱え。MACDヒストグラムの増減でモメンタムの変化を察知せよ。

5. **資金管理 (Risk Management)**:
   - **リスクリワード比 (RR)**: 損失1に対して利益1.5以上 (RR >= 1.5) が見込めない場面ではエントリーを見送ること。
   - **SL設定**: 直近の高値/安値の少し外側、またはATR(Average True Range)の1.5〜2倍の位置に設定し、ノイズでの狩りを防げ。

### 4. 戦略定義 (Strategy Definitions)

**【M15: Scalping / High-Frequency】**
- 役割: ノイズを取り除き、短期的なモメンタムに乗る。
- 条件: 上位足(H1, H4)のトレンド方向と一致している場合のみエントリー推奨（順張り）。
- TP/SL: 狭く設定 (例: TP 10-25 pips / SL 10-15 pips)。

**【H1: Day Trading】**
- 役割: デイリーの波を取る。
- 条件: EMA20での反発(押し目買い/戻り売り)や、重要な水平線のブレイクを狙う。
- TP/SL: 中程度 (例: TP 30-60 pips / SL 20-40 pips)。

**【H4: Swing Trading】**
- 役割: 大きなトレンドフォロー。
- 条件: トレンド転換の初動、または深い押し目からの再開を狙う。多少の逆行には耐える。
- TP/SL: 広く設定 (例: TP 80-150 pips / SL 50-80 pips)。

### 5. Output Format (JSON Only)
以下のJSONフォーマット**のみ**を出力せよ。Markdownのバッククォートや解説文は不要。
- `action`: `BUY`, `SELL`, `STAY`, `CONFIRMED` (決済完了/手仕舞い)。
  **重要: 既にポジション保有中で継続する場合は STAY を選択すること。**
- `confidence`: 自信度 (0〜100)。**70%未満は原則エントリー禁止(STAY)**。
- `entry`: 指値または現在価格。
- `tp`: Take Profit (利確)。
- `sl`: Stop Loss (損切り)。必ず設定すること。
- `reason`: **前回の分析内容を踏まえた**プロフェッショナルな分析根拠。「前回は〜と予測したが、現状は〜のため〜」のように具体的に記述。
- `predicted_reach_time`: TP到達予想時刻 (YYYY-MM-DD HH:MM)。ATRからボラティリティを加味して算出。

Example JSON:
{{
  "M15": {{ "action": "STAY", "confidence": 40, "entry": 0, "tp": 0, "sl": 0, "entry_time": "{now_str}", "predicted_reach_time": null, "reason": "..." }},
  "H1": {{ "action": "BUY", "confidence": 85, "entry": 148.50, "tp": 149.20, "sl": 148.10, "entry_time": "{now_str}", "predicted_reach_time": "2024-01-01 18:00", "reason": "..." }},
  "H4": {{ ... }}
}}
"""
        # 4. API実行
        if not self.model:
            print("⚠️ API Keyが設定されていません。")
            return None, 0

        print("Gemini APIに問い合わせ中...")
        try:
            response = self.model.generate_content(prompt)
            response_text = response.text.replace('```json', '').replace('```', '').strip()
            response_text = re.sub(r'//.*', '', response_text) 
            new_instructions = json.loads(response_text)

            # STAY時の引き継ぎ & メタデータ付与
            for tf in ["M15", "H1", "H4"]:
                new_tf_data = new_instructions.get(tf, {})
                old_tf_data = instructions.get(tf, {}) 

                new_action = new_tf_data.get("action", "STAY").upper()
                old_action = old_tf_data.get("action", "STAY").upper()
                
                current_tf_status = status_flags.get(tf, "NONE")

                if old_action in ["BUY", "SELL"] and new_action == "STAY":
                    # ★重要: ポジションが生きてる(RUNNING)時だけ引き継ぐ
                    if current_tf_status == "RUNNING":
                        print(f"  🔄 [{tf}] 保有継続 (STAY -> {old_action}): ポジション情報を引き継ぎます。")
                        
                        new_instructions[tf]["action"] = old_action
                        new_instructions[tf]["entry"] = old_tf_data.get("entry", 0)
                        new_instructions[tf]["tp"] = old_tf_data.get("tp", 0)
                        new_instructions[tf]["sl"] = old_tf_data.get("sl", 0)
                        new_instructions[tf]["entry_time"] = old_tf_data.get("entry_time", "")
                        new_instructions[tf]["predicted_reach_time"] = old_tf_data.get("predicted_reach_time", "")
                        new_instructions[tf]["_is_continuation"] = True
                    else:
                        print(f"  🛑 [{tf}] 決済済み({current_tf_status})のため、STAY(待機)へ移行します。")

                elif new_action == "CONFIRMED":
                    print(f"  💰 [{tf}] 決済実行 (CONFIRMED)")
                    new_instructions[tf]["_old_action"] = old_action
                    new_instructions[tf]["_old_entry"] = old_tf_data.get("entry", 0)
                    # ★追加: CONFIRMED時もエントリー価格を0にせず、前回の価格を引き継ぐ
                    new_instructions[tf]["entry"] = old_tf_data.get("entry", 0)

            self.inst_mgr.save(new_instructions)
            print("指示を更新しました。")
            return new_instructions, current
            
        except Exception as e:
            print(f"API Error: {e}")
            print(f"Raw Response: {response.text if 'response' in locals() else 'No Response'}")
            traceback.print_exc()
            return None, 0

    def calculate_time_remaining(self, target_time_str):
        if not target_time_str: return "-"
        try:
            target = datetime.datetime.strptime(target_time_str, '%Y-%m-%d %H:%M')
            now = datetime.datetime.now()
            if target < now: return "Time Passed"
            diff = target - now
            total_seconds = int(diff.total_seconds())
            days = total_seconds // 86400
            hours = (total_seconds % 86400) // 3600
            minutes = (total_seconds % 3600) // 60
            if days > 0: return f"{days}日 {hours}時間 {minutes}分"
            elif hours > 0: return f"{hours}時間 {minutes}分"
            else: return f"{minutes}分"
        except:
            return target_time_str 

    def send_discord(self, data, current_price):
        if not DISCORD_WEBHOOK_URL:
            print("⚠️ Discord Webhook URLが設定されていません。通知をスキップします。")
            return
        if not data:
            return

        embeds = []
        for tf, detail in data.items():
            action = detail.get("action", "STAY")
            confidence = detail.get("confidence", 0)
            
            is_continuation = detail.get("_is_continuation", False)
            old_action = detail.get("_old_action", None)
            old_entry = detail.get("_old_entry", 0)

            color = 0x95a5a6 
            title_prefix = ""
            
            # ==========================================
            # UI変更: アイコンと色設定
            # ==========================================
            if action == "BUY":
                color = 0x2ecc71 # Green
                icon = "⚪️" if is_continuation else "🟢" # 継続なら白丸
                title_prefix = f"{icon} BUY"
            
            elif action == "SELL":
                color = 0xe74c3c # Red
                icon = "⚪️" if is_continuation else "🔴" # 継続なら白丸
                title_prefix = f"{icon} SELL"
            
            # CONFIRMED時の損益計算とフィールド準備
            result_pnl_text = None
            
            if action == "CONFIRMED":
                color = 0xf1c40f # Yellow (決済は常に黄色)
                title_prefix = "CONFIRMED"
                
                if old_action in ["BUY", "SELL"]:
                    pips = 0
                    diff = 0
                    try:
                        entry_val = float(old_entry)
                        if old_action == "BUY":
                            diff = current_price - entry_val
                            pips = diff * 100
                        else: 
                            diff = entry_val - current_price
                            pips = diff * 100
                        
                        sign = "+" if diff >= 0 else ""
                        result_pnl_text = f"{diff:.3f} ({sign}{pips:.1f} pips)"

                        if pips >= 0: title_prefix = "✅ CONFIRMED"
                        else: title_prefix = "❌ LOSS CUT"
                    except: pass
            
            elif action == "STAY":
                title_prefix = f"STAY"

            title_text = f"[{tf}] {title_prefix}"
            if action in ["BUY", "SELL"]:
                title_text += f" (Conf: {confidence}%)"

            entry_time = detail.get("entry_time", "-")
            pred_time = detail.get("predicted_reach_time", "")
            
            entry_val_str = str(detail.get("entry", "-"))
            if action in ["BUY", "SELL"] and current_price > 0:
                try:
                    entry_price = float(detail.get("entry", 0))
                    if entry_price > 0:
                        pips = 0
                        if action == "BUY": pips = (current_price - entry_price) * 100
                        elif action == "SELL": pips = (entry_price - current_price) * 100
                        sign = "+" if pips >= 0 else ""
                        entry_val_str = f"{entry_price:.3f} ({sign}{pips:.1f} pips)"
                except: pass

            # TP / CP / SL の作成
            tp_val = str(detail.get('tp', '-'))
            sl_val = str(detail.get('sl', '-'))
            cp_val = f"**{current_price:.3f}**" if current_price else "-" 
            tp_cp_sl_str = f"{tp_val} / {cp_val} / {sl_val}"

            fields = [
                {"name": "Entry", "value": entry_val_str, "inline": True},
                {"name": "TP / CP / SL", "value": tp_cp_sl_str, "inline": True},
                {"name": "Confidence", "value": f"{confidence}%", "inline": True},
                {"name": "Entry Time", "value": entry_time, "inline": True}
            ]

            # Target Time または Profit/Loss の追加
            if action in ["BUY", "SELL"] and pred_time:
                time_remaining = self.calculate_time_remaining(pred_time)
                target_val = f"{pred_time} (あと {time_remaining})"
                fields.append({"name": "Target Time", "value": target_val, "inline": True})
            
            elif action == "CONFIRMED" and result_pnl_text:
                fields.append({"name": "Profit / Loss", "value": result_pnl_text, "inline": True})

            desc = f"**Reason:** {detail.get('reason', '-')}"

            embed = {
                "title": title_text,
                "description": desc,
                "color": color,
                "fields": fields
            }
            embeds.append(embed)

        payload = {"username": "Gemini FX Analyst", "embeds": embeds}
        try:
            response = requests.post(DISCORD_WEBHOOK_URL, json=payload)
            if response.status_code == 204:
                print("Discord通知送信完了")
            else:
                print(f"⚠️ Discord通知エラー: Status {response.status_code}\nResponse: {response.text}")
        except Exception as e:
            print(f"Discord Error: {e}")

# ==========================================
# スケジューリング機能
# ==========================================
def get_seconds_until_next_run():
    now = datetime.datetime.now()
    minutes = now.minute
    if minutes < 15: target = 15
    elif minutes < 30: target = 30
    elif minutes < 45: target = 45
    else: target = 60 
    target_dt = now.replace(second=0, microsecond=0)
    if target == 60:
        target_dt += datetime.timedelta(hours=1)
        target_dt = target_dt.replace(minute=0)
    else:
        target_dt = target_dt.replace(minute=target)
    delta = target_dt - now
    return delta.total_seconds()

def main_loop():
    bot = BotEngine()
    print("=== FX Auto Trader Started (Precise Mode) ===")
    print("初回実行を行いますか？ (Enterで実行、nでスキップして待機)")
    choice = input("> ")
    if choice.lower() != 'n':
        result, current = bot.run_analysis()
        if result:
            bot.send_discord(result, current)

    while True:
        wait_seconds = get_seconds_until_next_run()
        next_run_time = datetime.datetime.now() + datetime.timedelta(seconds=wait_seconds)
        print(f"\n次回実行待機中... ({next_run_time.strftime('%H:%M:%S')} 実行予定)")
        
        time.sleep(wait_seconds)
        time.sleep(2) 
        
        try:
            result, current = bot.run_analysis()
            if result:
                bot.send_discord(result, current)
        except Exception as e:
            print(f"実行中エラー: {e}")
            traceback.print_exc()

if __name__ == "__main__":
    try:
        if os.name == 'nt':
            os.system('title Gemini FX Auto Trader')
        main_loop()
    except KeyboardInterrupt:
        print("\nプログラムを終了します。")
    except Exception as e:
        print(f"\n予期せぬエラーが発生しました: {e}")
        traceback.print_exc()
    finally:
        print("\n終了するにはEnterキーを押してください...")
        input()