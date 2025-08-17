import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox
from matplotlib import font_manager, rcParams
import numpy as np
import warnings
from itertools import product

warnings.filterwarnings('ignore')

# 设置中文显示
font_path = "/System/Library/AssetsV2/com_apple_MobileAsset_Font7/3419f2a427639ad8c8e139149a287865a90fa17e.asset/AssetData/PingFang.ttc"
rcParams['font.sans-serif'] = [font_manager.FontProperties(fname=font_path).get_name()]
rcParams['axes.unicode_minus'] = False

# 读取数据
file_path = 'user_balance_table.csv'
df = pd.read_csv(file_path, encoding='utf-8')
df['report_date'] = pd.to_datetime(df['report_date'], format='%Y%m%d')
trend = df.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum()
trend = trend[trend.index >= '2014-03-01']

# 平稳性检验
def check_stationarity(ts):
    result = adfuller(ts)
    print('ADF统计量:', result[0])
    print('p值:', result[1])
    print("序列是平稳的" if result[1] <= 0.05 else "序列不平稳")

# 自动差分阶数
def auto_d(ts, max_d=2):
    for d in range(max_d + 1):
        if d == 0:
            if adfuller(ts)[1] < 0.05:
                return d
        else:
            ts_diff = ts.diff().dropna()
            if adfuller(ts_diff)[1] < 0.05:
                return d
            ts = ts_diff
    return max_d

# SARIMA 模型训练与预测
def sarima_forecast(ts, start_date, end_date, max_p=3, max_q=3, max_P=2, max_Q=2, s=7):
    best_aic = np.inf
    best_order = None
    best_seasonal_order = None
    d = auto_d(ts)
    print(f"自动选择差分阶数 d = {d}")

    # 参数组合
    pdq = list(product(range(max_p + 1), [d], range(max_q + 1)))
    seasonal_pdq = [(x[0], 1, x[1], s) for x in list(product(range(max_P + 1), range(max_Q + 1)))]

    print("正在搜索最优 SARIMA 参数...")
    for param in pdq:
        for seasonal_param in seasonal_pdq:
            try:
                model = ARIMA(ts, order=param, seasonal_order=seasonal_param)
                fitted = model.fit()
                if fitted.aic < best_aic:
                    best_aic = fitted.aic
                    best_order = param
                    best_seasonal_order = seasonal_param
            except:
                continue

    print(f'最优SARIMA参数: order={best_order}, seasonal_order={best_seasonal_order}, AIC={best_aic:.2f}')
    final_model = ARIMA(ts, order=best_order, seasonal_order=best_seasonal_order)
    fitted_model = final_model.fit()

    # 残差白噪声检验
    lb_test = acorr_ljungbox(fitted_model.resid, lags=10, return_df=True)
    print("Ljung-Box 残差检验结果:")
    print(lb_test)

    pred = fitted_model.predict(start=start_date, end=end_date, typ='levels')
    return pred, fitted_model

# 预测时间范围
predict_start = '2014-09-01'
predict_end = '2014-09-30'

# 分别预测申购和赎回
pred_purchase, model_purchase = sarima_forecast(trend['total_purchase_amt'], predict_start, predict_end)
pred_redeem, model_redeem = sarima_forecast(trend['total_redeem_amt'], predict_start, predict_end)

# 输出预测结果
print('\n2014年9月每日申购金额预测：')
print(pred_purchase)
print(f'申购总额预测：{pred_purchase.sum():.2f}')

print('\n2014年9月每日赎回金额预测：')
print(pred_redeem)
print(f'赎回总额预测：{pred_redeem.sum():.2f}')

# 保存预测结果
result_df = pd.DataFrame({
    'report_date': pred_purchase.index.strftime('%Y%m%d'),
    'purchase': pred_purchase.values.astype(int),
    'redeem': pred_redeem.values.astype(int)
})
result_df.to_csv('predict_201409_optimized.csv', index=False, encoding='utf-8')
print('\n预测结果已写入 predict_201409_optimized.csv')

# 可视化
plt.figure(figsize=(14,6))
plt.plot(trend.index, trend['total_purchase_amt'], label='历史申购', color='blue')
plt.plot(pred_purchase.index, pred_purchase, label='2014年9月申购预测', linestyle='--', color='orange')
plt.plot(pred_redeem.index, pred_redeem, label='2014年9月赎回预测', linestyle=':', color='green')
plt.xlabel('日期')
plt.ylabel('金额（分）')
plt.title('申购与赎回金额历史与预测（优化版）')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
