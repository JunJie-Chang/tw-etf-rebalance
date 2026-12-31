"""異常報酬與 CAR（SPEC 第 5 節）。"""
import pandas as pd


def abnormal_returns(data):
    """AR = 還原日報酬 − 報酬指數日報酬。"""
    rm = data["index"].tr.pct_change()
    return data["ret"].sub(rm, axis=0)


def event_average(df, value, event="event_id"):
    """先對同一事件的股票等權平均，再對事件等權平均。"""
    return df.groupby(event)[value].mean().mean()


def car_table(data, events):
    """每檔股票的 PRE、HOLD、POST CAR 與公告跳空。"""
    import numpy as np
    import config as C
    cal, ar = data["cal"], abnormal_returns(data)
    adj, ix, rows = data["px"]["close"] / data["cumf"], data["index"], []
    adj_open = data["px"]["open"] / data["cumf"]
    for r in events.itertuples():
        a, l, s = cal.get_loc(r.announce_date), cal.get_loc(r.last_forced_date), ar[r.stock_id]
        censored = l + C.POST_DAYS >= len(cal)
        A, N = cal[a], cal[a + 1]
        rows.append(dict(
            event_id=r.event_id, etf=r.etf, side=r.side, stock_id=r.stock_id, transition_days=r.transition_days,
            announce_date=r.announce_date, censored=censored,
            PRE=s.iloc[a - C.PRE_DAYS:a + 1].sum(), HOLD=s.iloc[a + 1:l + 1].sum(),
            POST=np.nan if censored else s.iloc[l + 1:l + 1 + C.POST_DAYS].sum(),
            GAP=(adj_open.at[N, r.stock_id] / adj[r.stock_id].loc[:A].dropna().iloc[-1])
                - ix.open[N] / ix.close[A]))
    return pd.DataFrame(rows)


def car_path(data, events, before=20, after=30):
    """以 A 為第 0 天的累積異常報酬路徑（先事件內平均，再事件間平均）；A−20 起累積。"""
    import numpy as np
    cal, ar, out = data["cal"], abnormal_returns(data).fillna(0), {}
    for eid, g in events.groupby("event_id"):
        a = cal.get_loc(g.announce_date.iloc[0])
        v = ar[list(g.stock_id)].iloc[a - before:a + after + 1].mean(axis=1).to_numpy()
        out[eid] = np.pad(v, (0, before + after + 1 - len(v)), constant_values=np.nan)
    return pd.DataFrame(out, index=range(-before, after + 1)).cumsum()
