import time

import ccxt
import pandas as pd


def fetch_okx_ohlcv(
    symbol: str,
    timeframe: str,
    candle_count: int,
) -> pd.DataFrame:
    """分批從 OKX 抓取歷史 K 線資料。"""

    exchange = ccxt.okx(
        {
            "enableRateLimit": True,
        }
    )

    exchange.load_markets()

    timeframe_ms = exchange.parse_timeframe(timeframe) * 1000

    since = (
        exchange.milliseconds()
        - candle_count * timeframe_ms
    )

    all_candles: list[list[float]] = []

    while len(all_candles) < candle_count:
        remaining = candle_count - len(all_candles)

        # OKX 每次只抓一小批，再逐頁累積。
        request_limit = min(300, remaining)

        batch = exchange.fetch_ohlcv(
            symbol=symbol,
            timeframe=timeframe,
            since=since,
            limit=request_limit,
        )

        if not batch:
            break

        all_candles.extend(batch)

        # 下一批從這一批最後一根 K 棒之後開始。
        since = int(batch[-1][0]) + timeframe_ms

        # 避免請求過快。
        time.sleep(exchange.rateLimit / 1000)

        if len(batch) < request_limit:
            break

    if not all_candles:
        raise RuntimeError("沒有從 OKX 取得 K 線資料。")

    columns = [
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]

    df = pd.DataFrame(
        all_candles,
        columns=columns,
    )

    df = (
        df.drop_duplicates(subset="timestamp")
        .sort_values("timestamp")
        .tail(candle_count)
        .reset_index(drop=True)
    )

    df["datetime"] = pd.to_datetime(
        df["timestamp"],
        unit="ms",
        utc=True,
    )

    df = df.set_index("datetime")

    # 移除尚未收完的最新 K 棒。
    now_ms = exchange.milliseconds()
    last_open_ms = int(df["timestamp"].iloc[-1])

    if now_ms < last_open_ms + timeframe_ms:
        df = df.iloc[:-1].copy()

    return df


if __name__ == "__main__":
    from config import (
        SYMBOL,
        TIMEFRAME,
        CANDLE_COUNT,
    )

    df = fetch_okx_ohlcv(
        symbol=SYMBOL,
        timeframe=TIMEFRAME,
        candle_count=CANDLE_COUNT,
    )

    print(df.head())
    print(df.tail())
    print(f"資料筆數：{len(df)}")
    print(f"資料範圍：{df.index[0]} ～ {df.index[-1]}")