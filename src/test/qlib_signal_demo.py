from __future__ import annotations

import pandas as pd
import qlib
from qlib.config import REG_US
from qlib.contrib.evaluate import backtest_daily, risk_analysis
from qlib.contrib.strategy import TopkDropoutStrategy
from qlib.data import D

# ==========================================
# 1. 数据区间延申至 2026 年 12 月
# ==========================================
PROVIDER_URI = "/root/.qlib/qlib_data/ib_us_daily"
REGION = REG_US
INSTRUMENTS = ["AAPL", "MSFT", "NVDA", "AMD", "AMZN", "META"]
BENCHMARK = "AAPL"  # 仅作示例占位，正式回测建议替换为对应指数/基准代码

START_TIME = "2022-01-01"
END_TIME = "2026-12-11"
TRAIN_END = "2025-12-31"
BACKTEST_START = "2026-01-01"
BACKTEST_END = "2026-12-11"
TOPK = 3
N_DROP = 1
HOLD_THRESH = 5


def main() -> None:
    # 2. 初始化 Qlib
    qlib.init(provider_uri=PROVIDER_URI, region=REGION)

    # 3. 检查本地日历最新可用日期，避免请求超出本地已更新数据的日期时异常
    cal = D.calendar(start_time=START_TIME, end_time=END_TIME, freq="day")
    if len(cal) == 0:
        raise RuntimeError(f"在 {PROVIDER_URI} 中未找到 {START_TIME} 至 {END_TIME} 的交易日历。")

    actual_end_dt = pd.Timestamp(cal[-1])
    data_start_dt = pd.Timestamp(cal[0])
    # 回测每一步都要读取下一交易日，最后一根 K 线不能当作截止日。
    backtest_limit = pd.Timestamp(cal[-2]) if len(cal) >= 2 else actual_end_dt
    train_end = pd.Timestamp(TRAIN_END)
    backtest_start = pd.Timestamp(BACKTEST_START)
    if train_end < data_start_dt:
        train_end = min(pd.Timestamp("2026-08-31"), backtest_limit)
        backtest_start = train_end + pd.offsets.BDay(1)
        print(
            f"本地数据从 {data_start_dt.strftime('%Y-%m-%d')} 开始，"
            f"训练截止改为 {train_end.strftime('%Y-%m-%d')}，"
            f"样本外从 {backtest_start.strftime('%Y-%m-%d')} 起。"
        )
    effective_end = min(pd.Timestamp(END_TIME), actual_end_dt).strftime("%Y-%m-%d")
    effective_bt_end = min(pd.Timestamp(BACKTEST_END), backtest_limit).strftime("%Y-%m-%d")
    effective_bt_start = max(backtest_start, data_start_dt).strftime("%Y-%m-%d")
    print(f"本地日历最新日期: {actual_end_dt.strftime('%Y-%m-%d')} | 本次回测截止日期: {effective_bt_end}")

    # 4. 读取特征与未来 1 日收益标签（标签仅用于训练与评估）
    fields = [
        "$close",
        "$volume",
        "Ref($close, -1) / $close - 1",              # 未来 1 日收益率（Label）
        "$close / Ref($close, 5) - 1",               # 过去 5 日动量
        "$close / Ref($close, 20) - 1",              # 过去 20 日动量
        "Std($close / Ref($close, 1) - 1, 10)",      # 近 10 日日收益波动率
    ]
    col_names = ["close", "volume", "label_1d", "ret_5d", "ret_20d", "vol_10d"]

    df = D.features(
        instruments=INSTRUMENTS,
        fields=fields,
        start_time=START_TIME,
        end_time=effective_end,
        freq="day",
    )
    df.columns = col_names

    # 转换为 (datetime, instrument) 方便截面排序与回测
    df = df.swaplevel("datetime", "instrument").sort_index()
    feature_cols = ["ret_5d", "ret_20d", "vol_10d"]

    # 注意：最新交易日因为还没有“未来 1 日”收盘价，label_1d 会是 NaN，这是正常现象
    print("\n最新特征样本预览（含最新交易日，label_1d 通常为 NaN）：")
    print(df[feature_cols + ["close", "volume"]].dropna().tail(10))

    dt_index = df.index.get_level_values("datetime")
    train_mask = dt_index <= train_end
    train_df = df.loc[train_mask].dropna(subset=feature_cols + ["label_1d"])

    signal_series: pd.Series
    try:
        import lightgbm as lgb

        if len(train_df) >= 50:
            model = lgb.LGBMRegressor(
                n_estimators=80,
                learning_rate=0.05,
                num_leaves=15,
                subsample_for_bin=2000,
                random_state=42,
                verbose=-1,
            )
            model.fit(train_df[feature_cols], train_df["label_1d"])
            valid_feat = df[feature_cols].dropna()
            pred = pd.Series(model.predict(valid_feat), index=valid_feat.index, name="score")
            signal_series = pred.reindex(df.index)
            print(f"\n已使用截至 {train_end.strftime('%Y-%m-%d')} 的 {len(train_df)} 条样本训练 LightGBM 并生成信号。")
        else:
            raise ValueError("训练样本不足，自动切换至规则动量信号。")
    except Exception as exc:
        print(f"\n未启用 LightGBM 模型（原因: {exc}），改用组合动量信号。")
        raw_score = 0.6 * df["ret_5d"] + 0.4 * df["ret_20d"]
        signal_series = raw_score.dropna().rename("score")

    valid_signals = signal_series.dropna()
    if valid_signals.empty:
        raise RuntimeError("未生成有效信号，请检查本地行情数据是否已更新到目标区间。")

    latest_dt = valid_signals.index.get_level_values("datetime").max()
    print(f"\n最新信号日期（{latest_dt.strftime('%Y-%m-%d')}）截面得分：")
    print(valid_signals.xs(latest_dt, level="datetime").sort_values(ascending=False))

    # 6. 2026-01-01 至 2026 年 12 月样本外日频回测
    if pd.Timestamp(effective_bt_start) > pd.Timestamp(effective_bt_end):
        raise RuntimeError(
            f"本地数据最新日期为 {actual_end_dt.strftime('%Y-%m-%d')}，"
            f"尚不足以覆盖 {effective_bt_start} 之后的回测区间。"
        )

    strategy = TopkDropoutStrategy(
        signal=valid_signals,
        topk=min(TOPK, len(INSTRUMENTS)),
        n_drop=N_DROP,
        hold_thresh=HOLD_THRESH,
    )

    report_df, _positions = backtest_daily(
        start_time=effective_bt_start,
        end_time=effective_bt_end,
        strategy=strategy,
        benchmark=BENCHMARK,
        exchange_kwargs={"trade_unit": 1},
    )

    metrics = risk_analysis(report_df["return"])
    print(f"\n2026 年回测净值报告（截至 {effective_bt_end} 的最后 5 个交易日）：")
    print(report_df.tail())
    print("\n2026 年样本外回测绩效汇总：")
    print(metrics)


if __name__ == "__main__":
    main()