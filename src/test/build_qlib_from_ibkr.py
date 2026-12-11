from __future__ import annotations

import argparse
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from ibapi.client import EClient
from ibapi.contract import Contract
from ibapi.common import BarData
from ibapi.wrapper import EWrapper


def make_stock_contract(symbol: str, exchange: str = "SMART", currency: str = "USD") -> Contract:
    c = Contract()
    c.symbol = symbol.upper()
    c.secType = "STK"
    c.exchange = exchange
    c.currency = currency
    return c


@dataclass
class FetchResult:
    bars: List[BarData]
    done_event: threading.Event
    error_msg: Optional[str] = None


class IBKRHistClient(EWrapper, EClient):
    def __init__(self) -> None:
        EClient.__init__(self, self)
        self._lock = threading.Lock()
        self._next_req_id = 1
        self._requests: Dict[int, FetchResult] = {}

    def next_req_id(self) -> int:
        with self._lock:
            rid = self._next_req_id
            self._next_req_id += 1
            return rid

    def historicalData(self, reqId: int, bar: BarData) -> None:
        with self._lock:
            item = self._requests.get(reqId)
            if item is not None:
                item.bars.append(bar)

    def historicalDataEnd(self, reqId: int, start: str, end: str) -> None:
        with self._lock:
            item = self._requests.get(reqId)
            if item is not None:
                item.done_event.set()

    def error(self, reqId: int, errorTime: int, errorCode: int, errorString: str, advancedOrderRejectJson: str = "") -> None:
        # 2100+ 多为农场连接状态或 API 提示，不能当成历史数据失败，否则请求会被提前结束。
        if errorCode >= 2100:
            print(f"[IB 提示] {errorCode}: {errorString}", flush=True)
            return
        print(f"[IB 错误] reqId={reqId} code={errorCode}: {errorString}", flush=True)
        with self._lock:
            item = self._requests.get(reqId)
            if item is not None:
                item.error_msg = f"code={errorCode}: {errorString}"
                item.done_event.set()

    def fetch_chunk(
        self,
        contract: Contract,
        end_dt_str: str,
        duration_str: str = "1 Y",
        bar_size: str = "1 day",
        what_to_show: str = "TRADES",
        use_rth: int = 1,
        timeout_sec: float = 120.0,
    ) -> List[BarData]:
        req_id = self.next_req_id()
        res = FetchResult(bars=[], done_event=threading.Event())
        with self._lock:
            self._requests[req_id] = res

        print(
            f"  请求 {contract.symbol} end={end_dt_str or 'now'} duration={duration_str} bar={bar_size}",
            flush=True,
        )
        self.reqHistoricalData(
            reqId=req_id,
            contract=contract,
            endDateTime=end_dt_str,
            durationStr=duration_str,
            barSizeSetting=bar_size,
            whatToShow=what_to_show,
            useRTH=use_rth,
            formatDate=1,
            keepUpToDate=False,
            chartOptions=[],
        )

        finished = res.done_event.wait(timeout=timeout_sec)
        with self._lock:
            self._requests.pop(req_id, None)

        if not finished:
            raise TimeoutError(f"reqHistoricalData 超时 ({contract.symbol}, end={end_dt_str})")
        if res.error_msg:
            raise RuntimeError(f"IBKR 请求失败 ({contract.symbol}): {res.error_msg}")
        return res.bars


def ib_end_datetime(cursor_end: pd.Timestamp) -> str:
    """IB 会卡住尚未到来的 endDateTime。结束日是今天或更晚时改为请求到当前时刻。"""
    today_et = datetime.now(ZoneInfo("America/New_York")).date()
    if cursor_end.date() >= today_et:
        return ""
    return f"{cursor_end.strftime('%Y%m%d')} 23:59:59 US/Eastern"


def _parse_ib_date(raw: str) -> pd.Timestamp:
    # IB 日线 formatDate=1 通常返回 "YYYYMMDD" 或带时区空格的前缀
    token = raw.strip().split(" ")[0]
    return pd.Timestamp(datetime.strptime(token, "%Y%m%d").date())


def fetch_history_chunked(
    client: IBKRHistClient,
    symbol: str,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    exchange: str = "SMART",
    currency: str = "USD",
    use_rth: int = 1,
    chunk_years: int = 1,
    sleep_sec: float = 1.2,
) -> pd.DataFrame:
    """按年倒推拉取 TRADES 日线，去重后返回以 date 为索引的 DataFrame。"""
    contract = make_stock_contract(symbol, exchange=exchange, currency=currency)
    cursor_end = end_date
    collected: Dict[pd.Timestamp, dict] = {}

    while cursor_end >= start_date:
        # IB endDateTime 格式示例："20261211 23:59:59 US/Eastern"
        end_str = ib_end_datetime(cursor_end)
        dur_str = f"{chunk_years} Y"
        bars = client.fetch_chunk(
            contract=contract,
            end_dt_str=end_str,
            duration_str=dur_str,
            bar_size="1 day",
            what_to_show="TRADES",
            use_rth=use_rth,
        )
        if not bars:
            break

        earliest_in_chunk: Optional[pd.Timestamp] = None
        for b in bars:
            dt = _parse_ib_date(b.date)
            if earliest_in_chunk is None or dt < earliest_in_chunk:
                earliest_in_chunk = dt
            if start_date <= dt <= end_date:
                collected[dt] = {
                    "open": float(b.open),
                    "high": float(b.high),
                    "low": float(b.low),
                    "close": float(b.close),
                    "volume": float(b.volume),
                }

        if earliest_in_chunk is None or earliest_in_chunk >= cursor_end:
            break
        cursor_end = earliest_in_chunk - timedelta(days=1)
        time.sleep(sleep_sec)

    if not collected:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    df = pd.DataFrame.from_dict(collected, orient="index")
    df.index = pd.DatetimeIndex(df.index, name="date")
    return df.sort_index()


def load_or_init_calendar(cal_file: Path, new_dates: List[pd.Timestamp]) -> List[pd.Timestamp]:
    existing: List[pd.Timestamp] = []
    if cal_file.exists():
        for line in cal_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s:
                existing.append(pd.Timestamp(s))
    merged = sorted(set(existing) | set(new_dates))
    cal_file.parent.mkdir(parents=True, exist_ok=True)
    cal_file.write_text("\n".join(d.strftime("%Y-%m-%d") for d in merged) + "\n", encoding="utf-8")
    return merged


def write_qlib_bin(bin_path: Path, series: pd.Series, calendar: List[pd.Timestamp]) -> None:
    """按 Qlib .bin 格式写入：首个 float32 为起始日历下标，其后为对齐日历的 float32 值。"""
    cal_idx = pd.DatetimeIndex(calendar)
    aligned = series.reindex(cal_idx).astype(np.float32).to_numpy()
    valid_pos = np.flatnonzero(~np.isnan(aligned))
    if len(valid_pos) == 0:
        return
    start_idx = int(valid_pos[0])
    payload = aligned[start_idx:]
    out = np.concatenate([np.array([float(start_idx)], dtype="<f4"), payload.astype("<f4")])
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    bin_path.write_bytes(out.tobytes())


def update_instruments(inst_file: Path, sym_ranges: Dict[str, tuple[pd.Timestamp, pd.Timestamp]]) -> None:
    inst_file.parent.mkdir(parents=True, exist_ok=True)
    existing_lines: Dict[str, str] = {}
    if inst_file.exists():
        for line in inst_file.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split("\t")
            if parts and parts[0]:
                existing_lines[parts[0].upper()] = line.strip()

    for sym, (d_min, d_max) in sym_ranges.items():
        existing_lines[sym.upper()] = f"{sym.upper()}\t{d_min.strftime('%Y-%m-%d')}\t{d_max.strftime('%Y-%m-%d')}"

    ordered = [existing_lines[k] for k in sorted(existing_lines.keys())]
    inst_file.write_text("\n".join(ordered) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="通过 IBKR TWS/Gateway 拉取日线并构建 Qlib 数据目录")
    parser.add_argument("--host", default="127.0.0.1", help="TWS/Gateway 主机地址（WSL2 可填 Windows 宿主机 IP）")
    parser.add_argument("--port", type=int, default=4002, help="API 端口（Gateway 模拟 4002 / 实盘 4001；TWS 模拟 7497 / 实盘 7496）")
    parser.add_argument("--client-id", type=int, default=19, help="IB API clientId")
    parser.add_argument("--symbols", nargs="+", default=["AAPL", "MSFT", "NVDA", "AMD", "AMZN", "META"])
    parser.add_argument("--start", default="2022-01-01", help="起始日期 YYYY-MM-DD")
    parser.add_argument("--end", default="2026-12-11", help="结束日期 YYYY-MM-DD")
    parser.add_argument("--provider-uri", default="/root/.qlib/qlib_data/ib_us_daily", help="Qlib 数据输出目录")
    parser.add_argument("--use-rth", type=int, default=1, help="1=仅常规交易时段，0=含盘前盘后")
    args = parser.parse_args()

    start_dt = pd.Timestamp(args.start)
    end_dt = pd.Timestamp(args.end)
    provider_dir = Path(args.provider_uri)

    client = IBKRHistClient()
    client.connect(args.host, args.port, clientId=args.client_id)
    api_thread = threading.Thread(target=client.run, daemon=True)
    api_thread.start()
    time.sleep(1.0)

    if not client.isConnected():
        raise RuntimeError(f"无法连接至 IBKR {args.host}:{args.port}，请检查 TWS/Gateway API 设置与网络连通性。")

    # 3 = delayed。没有实时行情订阅时，历史 K 线仍可按延迟数据返回。
    client.reqMarketDataType(3)

    all_frames: Dict[str, pd.DataFrame] = {}
    all_dates: List[pd.Timestamp] = []
    sym_ranges: Dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {}

    try:
        for sym in args.symbols:
            sym_u = sym.upper()
            print(f"[拉取] {sym_u} ({args.start} ~ {args.end}) ...", flush=True)
            df = fetch_history_chunked(
                client=client,
                symbol=sym_u,
                start_date=start_dt,
                end_date=end_dt,
                use_rth=args.use_rth,
            )
            if df.empty:
                print(f"[警告] {sym_u} 未返回有效 K 线，跳过。")
                continue
            all_frames[sym_u] = df
            all_dates.extend(list(df.index))
            sym_ranges[sym_u] = (df.index.min(), df.index.max())
            print(f"  -> 获取 {len(df)} 根日线（{df.index.min().strftime('%Y-%m-%d')} 至 {df.index.max().strftime('%Y-%m-%d')}）")
    finally:
        client.disconnect()

    if not all_frames:
        raise RuntimeError("没有拉取到任何标的的数据，请确认市场数据订阅与合约参数。")

    cal_file = provider_dir / "calendars" / "day.txt"
    calendar = load_or_init_calendar(cal_file, all_dates)
    # Qlib 回测会读取 day_future.txt；内容与已实现日历相同即可避免 future 日历告警。
    future_file = provider_dir / "calendars" / "day_future.txt"
    future_file.write_text(cal_file.read_text(encoding="utf-8"), encoding="utf-8")
    update_instruments(provider_dir / "instruments" / "all.txt", sym_ranges)

    fields = ["open", "high", "low", "close", "volume", "factor"]
    for sym_u, df in all_frames.items():
        feat_dir = provider_dir / "features" / sym_u.lower()
        priced = df.copy()
        # 1.0 表示按原始成交价下单，不再额外乘除复权因子。
        priced["factor"] = np.float32(1.0)
        for col in fields:
            write_qlib_bin(feat_dir / f"{col}.day.bin", priced[col], calendar)

    print(f"\n完成！Qlib 数据已写入: {provider_dir}", flush=True)
    print(f"日历总天数: {len(calendar)}（最新日期: {calendar[-1].strftime('%Y-%m-%d')}）", flush=True)


if __name__ == "__main__":
    main()
