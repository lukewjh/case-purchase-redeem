import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
from matplotlib import font_manager,rcParams
from statsmodels.tsa.statespace.sarimax import SARIMAX
import warnings
warnings.filterwarnings('ignore')

# ----------- 读数与预处理 -----------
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
daily.set_index('report_date', inplace=True)

# 可选：STL 用于观察（不参与特征）
_ = STL(daily['total_purchase_amt'], period=7).fit().plot()
plt.suptitle("申购金额 STL分解（观察用）", fontsize=12)
plt.tight_layout()
plt.show()

# ----------- 特征工程（核心：中位数/均值/临近数据权重） -----------
def build_features(y: pd.Series, alpha=0.3, win=7) -> pd.DataFrame:
    """
    生成外生特征（全部 shift(1)，确保仅用到“截止前一日”的信息）：
    - rolling median/mean（窗口=7）
    - EWMA（指数加权均值，体现临近数据更重要）
    - 滞后项：lag1, lag7
    - day_of_week 哑变量（周周期）
    """
    df_feat = pd.DataFrame(index=y.index)
    df_feat['roll_median'] = y.rolling(win, min_periods=1).median()
    df_feat['roll_mean']   = y.rolling(win, min_periods=1).mean()
    df_feat['ewm_mean']    = y.ewm(alpha=alpha, adjust=False).mean()
    df_feat['lag1']        = y.shift(1)
    df_feat['lag7']        = y.shift(7)
    # 星期几哑变量（周周期）
    dow = y.index.dayofweek
    for d in range(7):
        df_feat[f'dow_{d}'] = (dow == d).astype(int)
    # 训练时防泄露：全部特征向后移一天
    return df_feat.shift(1)

def fit_sarimax_with_grid(endog, exog, seasonal_period=7,
                          p_list=range(0,3), q_list=range(0,3),
                          P_list=range(0,2), Q_list=range(0,2),
                          d=1, D=1):
    best_aic = np.inf
    best = None
    for p in p_list:
        for q in q_list:
            for P in P_list:
                for Q in Q_list:
                    try:
                        m = SARIMAX(endog, order=(p,d,q),
                                    seasonal_order=(P,D,Q,seasonal_period),
                                    exog=exog,
                                    enforce_stationarity=False,
                                    enforce_invertibility=False)
                        r = m.fit(disp=False)
                        if r.aic < best_aic:
                            best_aic = r.aic
                            best = (p,d,q,P,D,Q,seasonal_period, r)
                    except Exception:
                        continue
    return best  # (p,d,q,P,D,Q,s, result)

def rolling_forecast(endog, start_date, end_date, base_model_result, feature_builder):
    """
    逐日滚动预测：
    - 每天构造“只用到前一日数据”的特征
    - 用 get_forecast(1, exog=当日特征) 预测
    - 将预测值回填到序列中，便于次日特征计算（roll/ewm/lag）
    """
    history = endog.copy()
    preds = []
    current = pd.date_range(start_date, end_date, freq='D')
    for dt in current:
        feats = feature_builder(history).loc[[dt]]  # 单行特征
        # 若首日特征全空，用最近历史填补
        if feats.isnull().all(axis=None):
            # 用最近一周的统计量填补
            last = feature_builder(history).iloc[[-1]].copy()
            feats = last
            feats.index = pd.DatetimeIndex([dt])
        # 缺失值兜底（例如初期lag7不可用）
        feats = feats.fillna(method='ffill').fillna(method='bfill').fillna(0)

        fc = base_model_result.get_forecast(steps=1, exog=feats)
        yhat = fc.predicted_mean.iloc[0]
        preds.append((dt, yhat))
        # 重要：把预测值追加到 history（便于下日特征递推）
        history.loc[dt] = yhat

    pred_series = pd.Series([v for _, v in preds], index=[t for t,_ in preds])
    return pred_series

# 切分：用 2014-08-31 及之前作为建模样本，预测 2014-09
train_end = '2014-08-31'
fc_start = '2014-09-01'
fc_end   = '2014-09-30'

def train_and_predict_one(target_series, label='purchase'):
    y = target_series.copy()
    y_train = y.loc[:train_end]

    # 特征（训练期）
    X_train = build_features(y_train)

    # 对齐：去掉训练期头部因 shift/lags 产生的空行
    keep = X_train.index.intersection(y_train.index)
    y_train = y_train.loc[keep]
    X_train = X_train.loc[keep].fillna(method='ffill').fillna(method='bfill').fillna(0)

    # 网格搜索 + 拟合
    best = fit_sarimax_with_grid(y_train, X_train, seasonal_period=7)
    (p,d,q,P,D,Q,s, result) = best
    print(f"[{label}] 最优参数: order=({p},{d},{q}), seasonal=({P},{D},{Q},{s}), AIC={result.aic:.2f}")

    # 逐日滚动预测（使用递推特征）
    pred = rolling_forecast(y.loc[:train_end], fc_start, fc_end, result, build_features)
    return pred, result

# 分别建模：申购 & 赎回
pred_purchase, model_purchase = train_and_predict_one(daily['total_purchase_amt'], 'purchase')
pred_redeem,  model_redeem  = train_and_predict_one(daily['total_redeem_amt'],  'redeem')

# ----------- 输出/保存 -----------
print("2014年9月每日申购金额预测：")
print(pred_purchase)
print(f"2014年9月申购金额总和预测：{pred_purchase.sum():.2f}")

print("2014年9月每日赎回金额预测：")
print(pred_redeem)
print(f"2014年9月赎回金额总和预测：{pred_redeem.sum():.2f}")

out = pd.DataFrame({
    'report_date': pred_purchase.index.strftime('%Y%m%d'),
    'purchase': pred_purchase.values,
    'redeem': pred_redeem.reindex(pred_purchase.index).values
})
out.to_csv('predict_201409.csv', index=False, encoding='utf-8')
print("预测结果已写入 predict_201409.csv")

# ----------- 可视化 -----------
plt.figure(figsize=(12,6))
daily['total_purchase_amt'].plot(label='历史申购')
pred_purchase.plot(style='--', label='2014-09 申购预测')
pred_redeem.plot(style=':', label='2014-09 赎回预测')
plt.title('申购/赎回：历史与2014-09预测（SARIMAX + 简单统计量特征 + 周期）')
plt.xlabel('日期'); plt.ylabel('金额')
plt.grid(True); plt.legend(); plt.tight_layout()
plt.show()
