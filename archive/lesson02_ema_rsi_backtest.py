from pathlib import Path
import time

import ccxt
import matplotlib.pyplot as plt
import pandas as pd


# =========================
# 1. 可以先改這裡的參數
# =========================
SYMBOL = "BTC/USDT"
TIMEFRAME = "1h"
CANDLE_COUNT = 3000

EMA_PERIOD = 200
RSI_PERIOD = 14
RSI_ENTRY = 30
RSI_EXIT = 70

INITIAL_CAPITAL = 10_000.0
FEE_RATE = 0.001  # 單邊 0.1%，進場與出場各收一次


def fetch_okx_ohlcv(
    symbol: str,
    timeframe: str,
    candle_count: int,
) -> pd.DataFrame:
    """分批抓取 OKX 歷史 K 線。"""

    exchange = ccxt.okx({"enableRateLimit": True})
    exchange.load_markets()

    timeframe_ms = exchange.parse_timeframe(timeframe) * 1000
    since = exchange.milliseconds() - candle_count * timeframe_ms

    all_candles: list[list[float]] = []

    while len(all_candles) < candle_count:
        remaining = candle_count - len(all_candles)
        limit = min(300, remaining)

        batch = exchange.fetch_ohlcv(
            symbol=symbol,
            timeframe=timeframe,
            since=since,
            limit=limit,
        )

        if not batch:
            break

        all_candles.extend(batch)

        # 下一次從最後一根 K 棒之後開始抓，避免重複。
        since = int(batch[-1][0]) + timeframe_ms

        # 遵守交易所速率限制。
        time.sleep(exchange.rateLimit / 1000)

        if len(batch) < limit:
            break

    if not all_candles:
        raise RuntimeError("沒有取得任何 OKX K 線資料。")

    columns = ["timestamp", "open", "high", "low", "close", "volume"]
    df = pd.DataFrame(all_candles, columns=columns)

    # 某些分頁可能重複，依時間去重並排序。
    df = (
        df.drop_duplicates(subset="timestamp")
        .sort_values("timestamp")
        .tail(candle_count)
        .reset_index(drop=True)
    )

    df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.set_index("datetime")

    # 移除仍在形成中的最新 K 棒，避免用到未完成資料。
    now_ms = exchange.milliseconds()
    last_open_ms = int(df["timestamp"].iloc[-1])
    if now_ms < last_open_ms + timeframe_ms:
        df = df.iloc[:-1].copy()

    return df


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """加入 EMA200 與 Wilder RSI。"""

    result = df.copy()

    result["ema"] = result["close"].ewm(
        span=EMA_PERIOD,
        adjust=False,
    ).mean()

    change = result["close"].diff()
    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)

    average_gain = gain.ewm(
        alpha=1 / RSI_PERIOD,
        adjust=False,
        min_periods=RSI_PERIOD,
    ).mean()

    average_loss = loss.ewm(
        alpha=1 / RSI_PERIOD,
        adjust=False,
        min_periods=RSI_PERIOD,
    ).mean()

    rs = average_gain / average_loss
    result["rsi"] = 100 - (100 / (1 + rs))

    # 處理完全沒有下跌的極端情況。
    result.loc[average_loss == 0, "rsi"] = 100

    return result


def add_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    簡單策略：
    進場：價格在 EMA200 上方，而且 RSI 從 30 下方向上穿越 30。
    出場：RSI 從 70 上方向下穿越 70，或收盤跌破 EMA200。
    """

    result = df.copy()

    result["entry_signal"] = (
        (result["close"] > result["ema"])
        & (result["rsi"].shift(1) <= RSI_ENTRY)
        & (result["rsi"] > RSI_ENTRY)
    )

    result["exit_signal"] = (
        (
            (result["rsi"].shift(1) >= RSI_EXIT)
            & (result["rsi"] < RSI_EXIT)
        )
        | (
            (result["close"].shift(1) >= result["ema"].shift(1))
            & (result["close"] < result["ema"])
        )
    )

    return result


def run_backtest(df: pd.DataFrame):
    """
    單向做多、一次只持有一筆倉位。

    訊號由第 i 根收盤後確認，
    實際交易使用第 i+1 根開盤價，
    避免偷看未來資料。
    """

    cash = INITIAL_CAPITAL
    btc_amount = 0.0
    in_position = False

    entry_time = None
    entry_price = None
    entry_equity = None

    trades: list[dict] = []
    equity_records: list[dict] = []

    for i in range(len(df) - 1):
        current = df.iloc[i]
        next_bar = df.iloc[i + 1]
        next_time = df.index[i + 1]
        next_open = float(next_bar["open"])

        # 先處理出場，再處理進場。
        if in_position and bool(current["exit_signal"]):
            exit_value_before_fee = btc_amount * next_open
            exit_fee = exit_value_before_fee * FEE_RATE
            cash = exit_value_before_fee - exit_fee

            pnl = cash - float(entry_equity)
            return_pct = (cash / float(entry_equity) - 1) * 100

            trades.append(
                {
                    "entry_time": entry_time,
                    "entry_price": entry_price,
                    "exit_time": next_time,
                    "exit_price": next_open,
                    "pnl_usdt": pnl,
                    "return_pct": return_pct,
                }
            )

            btc_amount = 0.0
            in_position = False
            entry_time = None
            entry_price = None
            entry_equity = None

        elif (not in_position) and bool(current["entry_signal"]):
            entry_fee = cash * FEE_RATE
            money_after_fee = cash - entry_fee
            btc_amount = money_after_fee / next_open

            entry_time = next_time
            entry_price = next_open
            entry_equity = cash

            cash = 0.0
            in_position = True

        close_price = float(current["close"])
        equity = cash if not in_position else btc_amount * close_price

        equity_records.append(
            {
                "datetime": df.index[i],
                "equity": equity,
            }
        )

    # 最後一根 K 棒收盤強制平倉，方便統計。
    final_time = df.index[-1]
    final_close = float(df["close"].iloc[-1])

    if in_position:
        exit_value_before_fee = btc_amount * final_close
        exit_fee = exit_value_before_fee * FEE_RATE
        cash = exit_value_before_fee - exit_fee

        pnl = cash - float(entry_equity)
        return_pct = (cash / float(entry_equity) - 1) * 100

        trades.append(
            {
                "entry_time": entry_time,
                "entry_price": entry_price,
                "exit_time": final_time,
                "exit_price": final_close,
                "pnl_usdt": pnl,
                "return_pct": return_pct,
            }
        )

    equity_records.append(
        {
            "datetime": final_time,
            "equity": cash,
        }
    )

    equity_df = pd.DataFrame(equity_records).set_index("datetime")
    trades_df = pd.DataFrame(trades)

    return cash, equity_df, trades_df


def calculate_metrics(
    df: pd.DataFrame,
    final_equity: float,
    equity_df: pd.DataFrame,
    trades_df: pd.DataFrame,
) -> dict:
    total_return_pct = (final_equity / INITIAL_CAPITAL - 1) * 100

    buy_hold_return_pct = (
        df["close"].iloc[-1] / df["close"].iloc[0] - 1
    ) * 100

    running_max = equity_df["equity"].cummax()
    drawdown = equity_df["equity"] / running_max - 1
    max_drawdown_pct = drawdown.min() * 100

    trade_count = len(trades_df)

    if trade_count > 0:
        wins = trades_df[trades_df["pnl_usdt"] > 0]
        losses = trades_df[trades_df["pnl_usdt"] < 0]

        win_rate_pct = len(wins) / trade_count * 100
        average_trade_pct = trades_df["return_pct"].mean()

        gross_profit = wins["pnl_usdt"].sum()
        gross_loss = abs(losses["pnl_usdt"].sum())

        profit_factor = (
            gross_profit / gross_loss
            if gross_loss > 0
            else float("inf")
        )
    else:
        win_rate_pct = 0.0
        average_trade_pct = 0.0
        profit_factor = 0.0

    return {
        "initial_capital": INITIAL_CAPITAL,
        "final_equity": final_equity,
        "total_return_pct": total_return_pct,
        "buy_hold_return_pct": buy_hold_return_pct,
        "max_drawdown_pct": max_drawdown_pct,
        "trade_count": trade_count,
        "win_rate_pct": win_rate_pct,
        "average_trade_pct": average_trade_pct,
        "profit_factor": profit_factor,
    }


def save_chart(
    df: pd.DataFrame,
    equity_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """輸出價格、訊號、RSI 與資產曲線圖。"""

    entry_points = df[df["entry_signal"]]
    exit_points = df[df["exit_signal"]]

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(15, 12),
        sharex=True,
        height_ratios=[2, 1, 1],
    )

    axes[0].plot(df.index, df["close"], label="BTC Close")
    axes[0].plot(df.index, df["ema"], label=f"EMA{EMA_PERIOD}")
    axes[0].scatter(
        entry_points.index,
        entry_points["close"],
        marker="^",
        label="Entry signal",
    )
    axes[0].scatter(
        exit_points.index,
        exit_points["close"],
        marker="v",
        label="Exit signal",
    )
    axes[0].set_title(f"{SYMBOL} EMA + RSI Backtest")
    axes[0].set_ylabel("Price (USDT)")
    axes[0].legend()

    axes[1].plot(df.index, df["rsi"], label=f"RSI{RSI_PERIOD}")
    axes[1].axhline(RSI_ENTRY, linestyle="--", label=f"Entry {RSI_ENTRY}")
    axes[1].axhline(RSI_EXIT, linestyle="--", label=f"Exit {RSI_EXIT}")
    axes[1].set_ylabel("RSI")
    axes[1].set_ylim(0, 100)
    axes[1].legend()

    axes[2].plot(equity_df.index, equity_df["equity"], label="Strategy equity")
    axes[2].axhline(
        INITIAL_CAPITAL,
        linestyle="--",
        label="Initial capital",
    )
    axes[2].set_ylabel("Equity (USDT)")
    axes[2].set_xlabel("Time")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.show()


def main() -> None:
    try:
        project_folder = Path(__file__).resolve().parent

        print("正在從 OKX 抓取歷史 K 線...")
        df = fetch_okx_ohlcv(
            symbol=SYMBOL,
            timeframe=TIMEFRAME,
            candle_count=CANDLE_COUNT,
        )

        df = add_indicators(df)
        df = add_signals(df)
        df = df.dropna().copy()

        final_equity, equity_df, trades_df = run_backtest(df)
        metrics = calculate_metrics(
            df=df,
            final_equity=final_equity,
            equity_df=equity_df,
            trades_df=trades_df,
        )

        data_path = project_folder / "okx_btc_ema_rsi_data.csv"
        trades_path = project_folder / "okx_btc_ema_rsi_trades.csv"
        chart_path = project_folder / "okx_btc_ema_rsi_backtest.png"

        df.to_csv(data_path)
        trades_df.to_csv(trades_path, index=False)

        print("\n========== 回測結果 ==========")
        print(f"資料範圍：{df.index[0]} ～ {df.index[-1]}")
        print(f"初始資金：{metrics['initial_capital']:,.2f} USDT")
        print(f"最終資金：{metrics['final_equity']:,.2f} USDT")
        print(f"策略報酬：{metrics['total_return_pct']:.2f}%")
        print(f"買入持有：{metrics['buy_hold_return_pct']:.2f}%")
        print(f"最大回撤：{metrics['max_drawdown_pct']:.2f}%")
        print(f"交易次數：{metrics['trade_count']}")
        print(f"勝率：{metrics['win_rate_pct']:.2f}%")
        print(f"平均每筆：{metrics['average_trade_pct']:.2f}%")
        print(f"Profit Factor：{metrics['profit_factor']:.2f}")
        print(f"假設手續費：單邊 {FEE_RATE * 100:.2f}%")
        print("==============================")

        print(f"\n行情與指標：{data_path}")
        print(f"逐筆交易紀錄：{trades_path}")
        print(f"回測圖表：{chart_path}")

        save_chart(df, equity_df, chart_path)

    except ccxt.NetworkError as error:
        print(f"網路連線錯誤：{error}")

    except ccxt.ExchangeError as error:
        print(f"交易所回傳錯誤：{error}")

    except Exception as error:
        print(f"未預期錯誤：{error}")


if __name__ == "__main__":
    main()
