from pathlib import Path

import ccxt
import matplotlib.pyplot as plt
import pandas as pd


def fetch_btc_data() -> pd.DataFrame:
    """抓取 okx BTC/USDT 的 1 小時 K 線資料。"""

    exchange = ccxt.okc(
        {
            "enableRateLimit": True,
        }
    )

    symbol = "BTC/USDT"
    timeframe = "1h"
    limit = 300

    candles = exchange.fetch_ohlcv(
        symbol=symbol,
        timeframe=timeframe,
        limit=limit,
    )

    columns = [
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]

    df = pd.DataFrame(candles, columns=columns)

    df["datetime"] = pd.to_datetime(
        df["timestamp"],
        unit="ms",
        utc=True,
    )

    df = df.set_index("datetime")

    return df


def main() -> None:
    try:
        df = fetch_btc_data()

        print("前五筆資料：")
        print(df.head())

        print("\n最後五筆資料：")
        print(df.tail())

        print(f"\n資料筆數：{len(df)}")
        print(f"最新收盤價：{df['close'].iloc[-1]:,.2f} USDT")
        print(f"最高收盤價：{df['close'].max():,.2f} USDT")
        print(f"最低收盤價：{df['close'].min():,.2f} USDT")

        project_folder = Path(__file__).resolve().parent
        csv_path = project_folder / "btc_usdt_1h.csv"
        chart_path = project_folder / "btc_usdt_1h.png"

        df.to_csv(csv_path)
        print(f"資料已儲存至：{csv_path}")

        ax = df["close"].plot(
            title="BTC/USDT 1-hour Closing Price",
            figsize=(12, 6),
        )

        ax.set_xlabel("Time")
        ax.set_ylabel("Price (USDT)")

        plt.tight_layout()
        plt.savefig(chart_path, dpi=150)
        print(f"圖表已儲存至：{chart_path}")

        plt.show()

    except ccxt.NetworkError as error:
        print(f"網路連線錯誤：{error}")

    except ccxt.ExchangeError as error:
        print(f"交易所回傳錯誤：{error}")

    except PermissionError as error:
        print(f"檔案權限錯誤：{error}")

    except Exception as error:
        print(f"未預期錯誤：{error}")


if __name__ == "__main__":
    main()