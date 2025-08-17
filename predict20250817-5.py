import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager,rcParams
import warnings
warnings.filterwarnings('ignore')
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX
import numpy as np

# 设置中文字体
font_path="/System/Library/AssetsV2/com_apple_MobileAsset_Font7/3419f2a427639ad8c8e139149a287865a90fa17e.asset/AssetData/PingFang.ttc"
rcParams['font.sans-serif'] = [font_manager.FontProperties(fname=font_path).get_name()]
rcParams['axes.unicode_minus'] = False

# 读取数据
file_path = 'user_balance_table.csv'
df = pd.read_csv(file_path, encoding='utf-8')

# 按日期汇总
trend = df.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum().reset_index()
trend['report_date'] = pd.to_datetime(trend['report_date'], format='%Y%m%d')
trend = trend[trend['report_date'] >= '2014-03-01'].sort_values('report_date')
trend.set_index('report_date', inplace=True)

# ---------------- 1. STL分解 ----------------
ts_purchase = trend['total_purchase_amt']
stl = STL(ts_purchase, period=7)  # 一周周期
res = stl.fit()

fig = res.plot()
plt.suptitle("申购金额 STL分解 (趋势+周期+残差)", fontsize=14)
plt.show()

# ---------------- 2. SARIMA建模 ----------------
best_aic = np.inf
best_order = None
best_seasonal_order = None
for p in range(0, 3):
    for q in range(0, 3):
        for P in range(0, 2):
            for Q in range(0, 2):
                try:
                    model = SARIMAX(ts_purchase, order=(p,1,q),
                                    seasonal_order=(P,1,Q,7),
                                    enforce_stationarity=False,
                                    enforce_invertibility=False)
                    result = model.fit(disp=False)
                    if result.aic < best_aic:
                        best_aic = result.aic
                        best_order = (p,1,q)
                        best_seasonal_order = (P,1,Q,7)
                except:
                    continue

print(f"最优SARIMA参数: order={best_order}, seasonal_order={best_seasonal_order}, AIC={best_aic:.2f}")

# ---------------- 3. 用最优参数建模并预测 ----------------
fit_purchase = SARIMAX(ts_purchase, order=best_order, seasonal_order=best_seasonal_order).fit(disp=False)
fit_redeem = SARIMAX(trend['total_redeem_amt'], order=best_order, seasonal_order=best_seasonal_order).fit(disp=False)

predict_start = '2014-09-01'
predict_end = '2014-09-30'
pred_purchase = fit_purchase.predict(start=predict_start, end=predict_end, typ='levels')
pred_redeem = fit_redeem.predict(start=predict_start, end=predict_end, typ='levels')

# 输出预测结果
print('2014年9月每日申购金额预测：')
print(pred_purchase)
print(f'2014年9月申购金额总和预测：{pred_purchase.sum():.2f}')
print('2014年9月每日赎回金额预测：')
print(pred_redeem)
print(f'2014年9月赎回金额总和预测：{pred_redeem.sum():.2f}')

# ---------------- 4. 可视化对比 ----------------
plt.figure(figsize=(12,6))
ts_purchase.plot(label='历史申购金额')
pred_purchase.plot(label='2014年9月申购预测', style='--')
pred_redeem.plot(label='2014年9月赎回预测', style=':')
plt.xlabel('报告日期')
plt.ylabel('金额')
plt.title('申购与赎回金额历史与2014年9月预测 (SARIMA + 周期因子)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
