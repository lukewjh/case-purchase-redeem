import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager,rcParams
from datetime import timedelta
import warnings
warnings.filterwarnings('ignore')

from statsmodels.tsa.statespace.sarimax import SARIMAX

# ====== 可选的二阶段模型（有就用，没有就跳过） ======
HAS_LGB, HAS_XGB = True, True
try:
    from lightgbm import LGBMRegressor
except Exception:
    HAS_LGB = False
try:
    from xgboost import XGBRegressor
except Exception:
    HAS_XGB = False

# ---------------- 1) 读数与基础处理 ----------------
# 设置中文字体
font_path="/System/Library/AssetsV2/com_apple_MobileAsset_Font7/3419f2a427639ad8c8e139149a287865a90fa17e.asset/AssetData/PingFang.ttc"
rcParams['font.sans-serif'] = [font_manager.FontProperties(fname=font_path).get_name()]
rcParams['axes.unicode_minus'] = False

file_path = 'user_balance_table.csv'
df = pd.read_csv(file_path, encoding='utf-8')

daily = (df.groupby('report_date')[['total_purchase_amt','total_redeem_amt']]
           .sum().reset_index())
daily['report_date'] = pd.to_datetime(daily['report_date'], format='%Y%m%d')
daily = daily[daily['report_date'] >= '2014-03-01'].sort_values('report_date')
daily = daily.set_index('report_date').asfreq('D')  # 确保日频（缺失补0/插值可选）
daily = daily.fillna(method='ffill')

# ---------------- 2) 节假日 & 关键日特征 ----------------
# 2014年常见法定节假日（覆盖3月之后与9月内）
CN_HOLIDAYS_2014 = set(pd.to_datetime([
    # 清明节
    "2014-04-05","2014-04-06","2014-04-07",
    # 劳动节
    "2014-05-01","2014-05-02","2014-05-03",
    # 端午节
    "2014-06-02",
    # 中秋节（预测月内：9月）
    "2014-09-06","2014-09-07","2014-09-08",
    # 国庆节（不在预测9月内，但留作特征）
    "2014-10-01","2014-10-02","2014-10-03","2014-10-04","2014-10-05","2014-10-06","2014-10-07",
]))

def build_calendar_features(idx: pd.DatetimeIndex) -> pd.DataFrame:
    dfc = pd.DataFrame(index=idx)
    dfc['dow'] = idx.dayofweek
    for d in range(7):
        dfc[f'dow_{d}'] = (dfc['dow'] == d).astype(int)
    dfc['is_weekend'] = dfc['dow'].isin([5,6]).astype(int)

    # 月初/月末/临近月末（现金流常有月度效应）
    dfc['is_month_start'] = idx.is_month_start.astype(int)
    dfc['is_month_end']   = idx.is_month_end.astype(int)
    # 月末前3天
    last_day = idx.to_series().dt.daysinmonth
    day     = idx.day
    dfc['near_month_end3'] = (last_day - day < 3).astype(int)

    # 节假日/节前1天/节后1天
    s = set(idx.date)
    dfc['is_holiday'] = [int(pd.Timestamp(d) in CN_HOLIDAYS_2014) for d in idx]
    dfc['pre_holiday1']  = [int((pd.Timestamp(d)+pd.Timedelta(days=1)) in CN_HOLIDAYS_2014) for d in idx]
    dfc['post_holiday1'] = [int((pd.Timestamp(d)-pd.Timedelta(days=1)) in CN_HOLIDAYS_2014) for d in idx]

    # 日历数值特征
    dfc['day']   = day
    dfc['month'] = idx.month
    dfc['weekofyear'] = idx.isocalendar().week.astype(int)

    dfc = dfc.drop(columns=['dow'])
    return dfc

def build_series_features(y: pd.Series, win=7, alpha=0.3) -> pd.DataFrame:
    """
    简单统计量特征（全部 shift(1)，避免未来泄露）：
    - 中位数 / 均值（滚动窗口） 
    - EWMA（临近数据更重要）
    - 滞后项：lag1, lag7, lag14
    """
    f = pd.DataFrame(index=y.index)
    f['roll_median'] = y.rolling(win, min_periods=1).median()
    f['roll_mean']   = y.rolling(win, min_periods=1).mean()
    f['ewm_mean']    = y.ewm(alpha=alpha, adjust=False).mean()
    f['lag1']  = y.shift(1)
    f['lag7']  = y.shift(7)
    f['lag14'] = y.shift(14)
    return f.shift(1)  # 保证只用到“截至前一日”的信息

def make_exog(y: pd.Series) -> pd.DataFrame:
    cal = build_calendar_features(y.index)
    ser = build_series_features(y)
    X = pd.concat([cal, ser], axis=1)
    X = X.fillna(method='ffill').fillna(method='bfill').fillna(0)
    return X

# ---------------- 3) SARIMAX 训练 + 参数搜索 ----------------
def fit_sarimax_grid(y, X, seasonal_period=7,
                     p_list=range(0,3), q_list=range(0,3),
                     P_list=range(0,2), Q_list=range(0,2),
                     d=1, D=1):
    best_aic, best = np.inf, None
    for p in p_list:
        for q in q_list:
            for P in P_list:
                for Q in Q_list:
                    try:
                        m = SARIMAX(y, order=(p,d,q),
                                    seasonal_order=(P,D,Q,seasonal_period),
                                    exog=X,
                                    enforce_stationarity=False,
                                    enforce_invertibility=False)
                        r = m.fit(disp=False)
                        if r.aic < best_aic:
                            best_aic, best = r.aic, (p,d,q,P,D,Q,seasonal_period,r)
                    except Exception:
                        continue
    return best

# ---------------- 4) 残差学习（可选） ----------------
def fit_residual_model(y_true: pd.Series, y_pred: pd.Series, X: pd.DataFrame):
    """
    用树模型学习残差：res = y - yhat
    返回 (model_or_None, feature_columns)
    """
    res = (y_true - y_pred).dropna()
    Xi  = X.loc[res.index]
    if HAS_LGB:
        model = LGBMRegressor(n_estimators=600, learning_rate=0.03, subsample=0.9,
                              colsample_bytree=0.9, max_depth=-1, random_state=42)
    elif HAS_XGB:
        model = XGBRegressor(n_estimators=800, learning_rate=0.03, subsample=0.9,
                             colsample_bytree=0.9, max_depth=6, random_state=42,
                             objective='reg:squarederror')
    else:
        return None, None
    model.fit(Xi, res.values)
    return model, Xi.columns.tolist()

def predict_with_residual(model, X):
    if model is None:
        return pd.Series(0, index=X.index)
    return pd.Series(model.predict(X), index=X.index)

# ---------------- 5) 滚动回测（评估稳健性） ----------------
def rmse(a,b): return np.sqrt(np.mean((a-b)**2))
def mape(a,b): 
    a = np.array(a); b = np.array(b)
    return np.mean(np.abs((a-b)/np.clip(a, 1e-9, None))) * 100
def smape(a,b):
    a = np.array(a); b = np.array(b)
    return 100*np.mean(2*np.abs(a-b)/(np.abs(a)+np.abs(b)+1e-9))

def backtest(y: pd.Series, label='purchase', start='2014-05-01', step_days=7):
    """
    扩展窗口：每次训练到 t，用 (t, t+step-1) 做验证
    """
    y = y.copy()
    Xfull = make_exog(y)
    dates = y.loc[start:].index
    preds, trues = [], []
    i = 0
    while i < len(dates):
        end_train = dates[i] - timedelta(days=1)
        end_val   = min(dates[i] + timedelta(days=step_days-1), y.index[-1])
        if end_train <= y.index[0] + timedelta(days=30):  # 至少留一个月训练
            i += step_days; continue

        y_tr = y.loc[:end_train]
        X_tr = Xfull.loc[:end_train]
        # 搜索并拟合
        best = fit_sarimax_grid(y_tr, X_tr, seasonal_period=7)
        if best is None: 
            i += step_days; continue
        (p,d,q,P,D,Q,s,r) = best

        # 逐日预测（使用真实特征，但特征已shift(1)，无未来泄露）
        horizon = pd.date_range(dates[i], end_val, freq='D')
        # 直接批量出预测
        X_val = Xfull.loc[horizon]
        yhat  = r.get_forecast(steps=len(horizon), exog=X_val).predicted_mean
        # 残差学习
        model_res, feat_cols = fit_residual_model(y_tr, r.fittedvalues, X_tr)
        res_adj = predict_with_residual(model_res, X_val[feat_cols] if model_res else X_val)
        yhat2 = (yhat + res_adj).clip(lower=0)


        preds.append(yhat2)
        trues.append(y.loc[horizon])
        i += step_days

    preds = pd.concat(preds) if preds else pd.Series(dtype=float)
    trues = pd.concat(trues) if trues else pd.Series(dtype=float)
    if len(preds) > 0:
        print(f"[{label}] 回测样本={len(preds)}  RMSE={rmse(trues, preds):.2f}  MAPE={mape(trues, preds):.2f}%  sMAPE={smape(trues, preds):.2f}%")
    return preds, trues

# ---------------- 6) 训练全量 + 生成 2014-09 预测 ----------------
def train_and_predict(y: pd.Series, label='purchase'):
    X = make_exog(y)
    # 用 2014-08-31 之前训练，预测 2014-09 全月
    train_end = pd.Timestamp('2014-08-31')
    fc_idx    = pd.date_range('2014-09-01','2014-09-30',freq='D')

    y_tr, X_tr = y.loc[:train_end], X.loc[:train_end]
    best = fit_sarimax_grid(y_tr, X_tr, seasonal_period=7)
    if best is None:
        raise RuntimeError(f"[{label}] SARIMAX 训练失败（无可用参数组合）")
    (p,d,q,P,D,Q,s,r) = best
    print(f"[{label}] 最优参数: order=({p},{d},{q}) seasonal=({P},{D},{Q},{s})  AIC={r.aic:.2f}")

    # 一次性给出 9 月的 exog，再预测
    X_fc = X.loc[fc_idx]
    base_pred = r.get_forecast(steps=len(fc_idx), exog=X_fc).predicted_mean

    # 残差学习（可选）
    model_res, feat_cols = fit_residual_model(y_tr, r.fittedvalues, X_tr)
    res_adj = predict_with_residual(model_res, X_fc[feat_cols] if model_res else X_fc)
    final_pred = (base_pred + res_adj).clip(lower=0)
    return final_pred, r, model_res, feat_cols if model_res else None

# ============ 运行：回测 + 产出预测 ============
y_purchase = daily['total_purchase_amt']
y_redeem   = daily['total_redeem_amt']

# 回测（看泛化表现）
_ = backtest(y_purchase, 'purchase', start='2014-05-01', step_days=7)
_ = backtest(y_redeem,   'redeem',   start='2014-05-01', step_days=7)

# 训练全量 + 预测 2014-09
pred_purchase, m_pur, res_pur, cols_pur = train_and_predict(y_purchase, 'purchase')
pred_redeem,  m_red, res_red, cols_red  = train_and_predict(y_redeem,   'redeem')

# 导出 CSV
out = pd.DataFrame({
    'report_date': pred_purchase.index.strftime('%Y%m%d'),
    'purchase': pred_purchase.values,
    'redeem':   pred_redeem.reindex(pred_purchase.index).values
})
out.to_csv('predict_201409.csv', index=False, encoding='utf-8')
print("预测结果已写入 predict_201409.csv")

# 可视化
plt.figure(figsize=(12,6))
y_purchase.plot(label='历史申购')
pred_purchase.plot(style='--', label='2014-09 申购预测')
pred_redeem.plot(style=':', label='2014-09 赎回预测')
plt.title('申购/赎回：历史与2014-09预测（SARIMAX + 外生特征 + 残差学习）')
plt.xlabel('日期'); plt.ylabel('金额'); plt.grid(True); plt.legend(); plt.tight_layout()
plt.show()
