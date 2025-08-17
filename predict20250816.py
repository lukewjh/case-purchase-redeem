import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager, rcParams
import warnings
warnings.filterwarnings('ignore')

from statsmodels.tsa.statespace.sarimax import SARIMAX
from pmdarima import auto_arima

# 设置matplotlib显示中文
font_path="/System/Library/AssetsV2/com_apple_MobileAsset_Font7/3419f2a427639ad8c8e139149a287865a90fa17e.asset/AssetData/PingFang.ttc"
rcParams['font.sans-serif'] = [font_manager.FontProperties(fname=font_path).get_name()]
rcParams['axes.unicode_minus'] = False

# 读取数据
file_path = 'user_balance_table.csv'
df = pd.read_csv(file_path, encoding='utf-8')

# 按日期汇总
trend = df.groupby('report_date')[['total_purchase_amt','total_redeem_amt']].sum().reset_index()
trend['report_date'] = pd.to_datetime(trend['report_date'], format='%Y%m%d')
trend = trend[trend['report_date'] >= '2014-03-01'].sort_values('report_date')
trend.set_index('report_date', inplace=True)

# 对申购和赎回做log平稳化
ts_purchase = np.log(trend['total_purchase_amt'] + 1)
ts_redeem = np.log(trend['total_redeem_amt'] + 1)

# ================== 自动寻找最佳SARIMA参数 ==================
print("正在自动选择申购金额SARIMA参数...")
auto_model_purchase = auto_arima(ts_purchase, seasonal=True, m=30, trace=True, error_action='ignore', suppress_warnings=True)
print(auto_model_purchase.summary())

print("正在自动选择赎回金额SARIMA参数...")
auto_model_redeem = auto_arima(ts_redeem, seasonal=True, m=30, trace=True, error_action='ignore', suppress_warnings=True)
print(auto_model_redeem.summary())

# 使用auto_arima得到的参数建立SARIMA模型
order_purchase = auto_model_purchase.order
seasonal_order_purchase = auto_model_purchase.seasonal_order

order_redeem = auto_model_redeem.order
seasonal_order_redeem = auto_model_redeem.seasonal_order

# ================== 建模与预测 ==================
predict_start = '2014-09-01'
predict_end = '2014-09-30'

# 申购金额预测
model_purchase = SARIMAX(ts_purchase, order=order_purchase, seasonal_order=seasonal_order_purchase)
fit_purchase = model_purchase.fit(disp=False)
pred_purchase_log = fit_purchase.predict(start=predict_start, end=predict_end)
pred_purchase = np.exp(pred_purchase_log) - 1  # 反对数

# 赎回金额预测
model_redeem = SARIMAX(ts_redeem, order=order_redeem, seasonal_order=seasonal_order_redeem)
fit_redeem = model_redeem.fit(disp=False)
pred_redeem_log = fit_redeem.predict(start=predict_start, end=predict_end)
pred_redeem = np.exp(pred_redeem_log) - 1

# ================== 输出结果 ==================
result_df = pd.DataFrame({
    'report_date': pred_purchase.index.strftime('%Y%m%d'),
    'purchase': pred_purchase.values,
    'redeem': pred_redeem.values
})
result_df.to_csv('predict_201409_sarima.csv', index=False, encoding='utf-8')
print("预测结果已写入 predict_201409_sarima.csv")
print("2014年9月申购总额预测：", pred_purchase.sum())
print("2014年9月赎回总额预测：", pred_redeem.sum())

# ================== 可视化 ==================
plt.figure(figsize=(12,6))
trend['total_purchase_amt'].plot(label='历史申购金额')
trend['total_redeem_amt'].plot(label='历史赎回金额')
pred_purchase.plot(label='2014年9月申购预测', style='--')
pred_redeem.plot(label='2014年9月赎回预测', style=':')
plt.xlabel('报告日期')
plt.ylabel('金额')
plt.title('余额宝申购/赎回历史与预测（SARIMA）')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
