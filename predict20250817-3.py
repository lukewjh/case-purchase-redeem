import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager, rcParams
import warnings
warnings.filterwarnings('ignore')

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.arima.model import ARIMA
from pmdarima import auto_arima

# ----------------- 中文显示 -----------------
font_path="/System/Library/AssetsV2/com_apple_MobileAsset_Font7/3419f2a427639ad8c8e139149a287865a90fa17e.asset/AssetData/PingFang.ttc"
rcParams['font.sans-serif'] = [font_manager.FontProperties(fname=font_path).get_name()]
rcParams['axes.unicode_minus'] = False

# ----------------- 读取数据 -----------------
file_path = 'user_balance_table.csv'
df = pd.read_csv(file_path, encoding='utf-8')

trend = df.groupby('report_date')[['total_purchase_amt','total_redeem_amt']].sum().reset_index()
trend['report_date'] = pd.to_datetime(trend['report_date'], format='%Y%m%d')
trend = trend[trend['report_date'] >= '2014-03-01'].sort_values('report_date')
trend.set_index('report_date', inplace=True)

# ----------------- 申购建模（保持之前方法） -----------------
exog_purchase = pd.DataFrame(index=trend.index)
exog_purchase['month_start_peak'] = ((trend.index.day <= 3) | (trend.index.day == 15)).astype(int)

ts_purchase = trend['total_purchase_amt']

auto_model_purchase = auto_arima(ts_purchase, seasonal=True, m=30,
                                 max_p=10, max_q=10, max_P=5, max_Q=5,
                                 exogenous=exog_purchase,
                                 trace=False, error_action='ignore', suppress_warnings=True)

order_purchase = auto_model_purchase.order
seasonal_order_purchase = auto_model_purchase.seasonal_order

model_purchase = SARIMAX(ts_purchase, 
                         order=order_purchase, 
                         seasonal_order=seasonal_order_purchase,
                         exog=exog_purchase)
fit_purchase = model_purchase.fit(disp=False)

# ----------------- 赎回建模（趋势+残差） -----------------
ts_redeem = trend['total_redeem_amt']

# 1. 计算趋势：7天滚动均值
trend_redeem = ts_redeem.rolling(window=7, min_periods=1).mean()

# 2. 残差
residual_redeem = ts_redeem - trend_redeem

# 3. 残差建模
auto_model_resid = auto_arima(residual_redeem.dropna(), seasonal=False,
                              max_p=5, max_q=5,
                              trace=False, error_action='ignore', suppress_warnings=True)

order_resid = auto_model_resid.order
model_resid = ARIMA(residual_redeem, order=order_resid)
fit_resid = model_resid.fit()

# ----------------- 预测 2014年9月 -----------------
predict_start = '2014-09-01'
predict_end = '2014-09-30'
pred_dates = pd.date_range(start=predict_start, end=predict_end)

# 申购预测
pred_exog_purchase = pd.DataFrame(index=pred_dates)
pred_exog_purchase['month_start_peak'] = ((pred_dates.day <= 3) | (pred_dates.day == 15)).astype(int)
pred_purchase = fit_purchase.predict(start=predict_start, end=predict_end, exog=pred_exog_purchase)

# 赎回预测
# 趋势预测：保持最后一天趋势
trend_pred = pd.Series(trend_redeem[-1], index=pred_dates)
# 残差预测
resid_pred = fit_resid.predict(start=predict_start, end=predict_end)
pred_redeem = trend_pred + resid_pred

# ----------------- 输出 CSV -----------------
result_df = pd.DataFrame({
    'report_date': pred_dates.strftime('%Y%m%d'),
    'purchase': pred_purchase.values,
    'redeem': pred_redeem.values
})
result_df.to_csv('predict_201409_trend_resid.csv', index=False, encoding='utf-8')

# ----------------- 可视化 -----------------
plt.figure(figsize=(12,6))
trend['total_purchase_amt'].plot(label='历史申购金额')
trend['total_redeem_amt'].plot(label='历史赎回金额')
pred_purchase.plot(label='2014年9月申购预测', style='--')
pred_redeem.plot(label='2014年9月赎回预测', style=':')
plt.xlabel('报告日期')
plt.ylabel('金额')
plt.title('余额宝申购/赎回历史与预测（申购SARIMAX + 赎回趋势+残差）')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
