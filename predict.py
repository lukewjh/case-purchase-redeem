import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from matplotlib import font_manager, rcParams
from statsmodels.tsa.stattools import adfuller
import numpy as np
import warnings

warnings.filterwarnings('ignore')

# 设置matplotlib显示中文和负号
font_path="/System/Library/AssetsV2/com_apple_MobileAsset_Font7/3419f2a427639ad8c8e139149a287865a90fa17e.asset/AssetData/PingFang.ttc"
rcParams['font.sans-serif'] = [font_manager.FontProperties(fname=font_path).get_name()]
rcParams['axes.unicode_minus'] = False

# 读取数据
file_path = 'user_balance_table.csv'
df = pd.read_csv(file_path, encoding='utf-8')

# 按日期汇总申购和赎回金额
trend = df.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum()
trend.index = pd.to_datetime(trend.index, format='%Y%m%d')

# 截取2014-03-01以后的数据
trend = trend[trend.index >= '2014-03-01']

# ARIMA建模与预测函数
def arima_forecast(ts, start_date, end_date, max_p=10, max_q=10, d=1):
    best_aic = np.inf
    best_order = None
    for p in range(max_p+1):
        for q in range(max_q+1):
            if p == 0 and q == 0:
                continue
            try:
                model = ARIMA(ts, order=(p,d,q))
                result = model.fit()
                if result.aic < best_aic:
                    best_aic = result.aic
                    best_order = (p,d,q)
            except:
                continue
    print(f'最优ARIMA参数(p,d,q)：{best_order}, AIC={best_aic:.2f}')
    model_fit = ARIMA(ts, order=best_order).fit()
    pred = model_fit.predict(start=start_date, end=end_date, typ='levels')
    return pred

# 预测2014年9月申购和赎回
predict_start = '2014-09-01'
predict_end = '2014-09-30'

pred_purchase = arima_forecast(trend['total_purchase_amt'], predict_start, predict_end)
pred_redeem = arima_forecast(trend['total_redeem_amt'], predict_start, predict_end)

# 输出预测结果
print('2014年9月每日申购金额预测：')
print(pred_purchase)
print(f'申购总额预测：{pred_purchase.sum():.2f}')
print('2014年9月每日赎回金额预测：')
print(pred_redeem)
print(f'赎回总额预测：{pred_redeem.sum():.2f}')

# 保存预测结果
result_df = pd.DataFrame({
    'report_date': pred_purchase.index.strftime('%Y%m%d'),
    'purchase': pred_purchase.values.astype(int),
    'redeem': pred_redeem.values.astype(int)
})
result_df.to_csv('predict_201409.csv', index=False, encoding='utf-8')
print('预测结果已写入 predict_201409.csv')

# 可视化
plt.figure(figsize=(12,6))
trend['total_purchase_amt'].plot(label='历史申购', color='blue')
pred_purchase.plot(label='2014年9月申购预测', linestyle='--', color='orange')
pred_redeem.plot(label='2014年9月赎回预测', linestyle=':', color='green')
plt.xlabel('日期')
plt.ylabel('金额（分）')
plt.title('申购与赎回金额历史与预测')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ADF检验封装
def adf_test(ts, name='序列'):
    print(f'===== ADF检验：{name}原序列 =====')
    adf_res = adfuller(ts)
    print(f'ADF统计量: {adf_res[0]:.4f}, p值: {adf_res[1]:.4f}, 临界值: {adf_res[4]}')
    
    print(f'===== ADF检验：{name}一阶差分 =====')
    adf_res_diff = adfuller(ts.diff().dropna())
    print(f'ADF统计量: {adf_res_diff[0]:.4f}, p值: {adf_res_diff[1]:.4f}, 临界值: {adf_res_diff[4]}')

adf_test(trend['total_purchase_amt'], '申购金额')
adf_test(trend['total_redeem_amt'], '赎回金额')
