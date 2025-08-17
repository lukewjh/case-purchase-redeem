import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from matplotlib import font_manager, rcParams
from statsmodels.stats.diagnostic import acorr_ljungbox
import numpy as np
import warnings

warnings.filterwarnings('ignore')

# 设置中文显示
font_path="/System/Library/AssetsV2/com_apple_MobileAsset_Font7/3419f2a427639ad8c8e139149a287865a90fa17e.asset/AssetData/PingFang.ttc" 
rcParams['font.sans-serif'] = [font_manager.FontProperties(fname=font_path).get_name()] 
rcParams['axes.unicode_minus'] = False

# 读取数据
file_path = 'user_balance_table.csv'
df = pd.read_csv(file_path, encoding='utf-8')

# 转换日期格式并按日期汇总
df['report_date'] = pd.to_datetime(df['report_date'], format='%Y%m%d')
trend = df.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum()

# 截取2014-03-01以后的数据
trend = trend[trend.index >= '2014-03-01']

# 平稳性检验函数
def check_stationarity(ts):
    result = adfuller(ts)
    print('ADF统计量:', result[0])
    print('p值:', result[1])
    if result[1] <= 0.05:
        print("序列是平稳的")
    else:
        print("序列不平稳")

# 自动选择差分阶数
def auto_d(ts, max_d=2):
    for d in range(max_d + 1):
        if d == 0:
            if adfuller(ts)[1] < 0.05:
                return d
        else:
            diff = ts.diff().dropna()
            if adfuller(diff)[1] < 0.05:
                return d
            ts = diff
    return max_d

# 改进的ARIMA建模函数（考虑季节性、AIC/BIC、Ljung-Box）
def sarima_forecast(ts, start_date, end_date, max_p=5, max_q=5, max_P=2, max_Q=2, s=7):
    best_aic = np.inf
    best_order = None
    best_seasonal_order = None

    d = auto_d(ts)
    print(f"自动选择差分阶数 d = {d}")

    for p in range(max_p + 1):
        for q in range(max_q + 1):
            for P in range(max_P + 1):
                for Q in range(max_Q + 1):
                    try:
                        order = (p, d, q)
                        seasonal_order = (P, 1, Q, s)
                        model = ARIMA(ts, order=order, seasonal_order=seasonal_order)
                        fitted = model.fit()
                        if fitted.aic < best_aic:
                            best_aic = fitted.aic
                            best_order = order
                            best_seasonal_order = seasonal_order
                    except:
                        continue

    print(f'最优SARIMA参数: order={best_order}, seasonal_order={best_seasonal_order}, AIC={best_aic:.2f}')
    model = ARIMA(ts, order=best_order, seasonal_order=best_seasonal_order)
    fitted_model = model.fit()

    # 残差白噪声检验
    lb_test = acorr_ljungbox(fitted_model.resid, lags=10, return_df=True)
    print("Ljung-Box 残差检验结果:")
    print(lb_test)

    pred = fitted_model.predict(start=start_date, end=end_date, typ='levels')
    return pred

# 预测时间范围
predict_start = '2014-09-01'
predict_end = '2014-09-30'

# 分别预测申购和赎回
pred_purchase = sarima_forecast(trend['total_purchase_amt'], predict_start, predict_end)
pred_redeem = sarima_forecast(trend['total_redeem_amt'], predict_start, predict_end)

# 输出结果
print('\n2014年9月每日申购金额预测：')
print(pred_purchase)
print(f'申购总额预测：{pred_purchase.sum():.2f}')

print('\n2014年9月每日赎回金额预测：')
print(pred_redeem)
print(f'赎回总额预测：{pred_redeem.sum():.2f}')

# 保存结果
result_df = pd.DataFrame({
    'report_date': pred_purchase.index.strftime('%Y%m%d'),
    'purchase': pred_purchase.values.astype(int),
    'redeem': pred_redeem.values.astype(int)
})
result_df.to_csv('predict_201409_optimized.csv', index=False, encoding='utf-8')
print('\n预测结果已写入 predict_201409_optimized.csv')

# 可视化
plt.figure(figsize=(14,6))
trend['total_purchase_amt'].plot(label='历史申购', color='blue')
pred_purchase.plot(label='2014年9月申购预测', linestyle='--', color='orange')
pred_redeem.plot(label='2014年9月赎回预测', linestyle=':', color='green')
plt.xlabel('日期')
plt.ylabel('金额（分）')
plt.title('申购与赎回金额历史与预测（优化版）')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
