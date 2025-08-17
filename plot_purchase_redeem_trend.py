import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
import warnings
warnings.filterwarnings('ignore')
from statsmodels.tsa.arima.model import ARIMA
from matplotlib import font_manager, rcParams
import numpy as np
from statsmodels.tsa.stattools import adfuller
import warnings
from statsmodels.tools.sm_exceptions import ValueWarning
warnings.filterwarnings('ignore', category=ValueWarning)

# 设置matplotlib显示中文和负号
font_path="/System/Library/AssetsV2/com_apple_MobileAsset_Font7/3419f2a427639ad8c8e139149a287865a90fa17e.asset/AssetData/PingFang.ttc"
rcParams['font.sans-serif'] = [font_manager.FontProperties(fname=font_path).get_name()]
rcParams['axes.unicode_minus'] = False

# 读取CSV文件，指定UTF-8编码
file_path = 'user_balance_table.csv'
df = pd.read_csv(file_path, encoding='utf-8')

# 按报告日期汇总申购和赎回金额
trend = df.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum().reset_index()

# 将报告日期转换为日期格式，便于绘图
trend['report_date'] = pd.to_datetime(trend['report_date'], format='%Y%m%d')

# 截取2014-03到最后的数据
trend = trend[trend['report_date'] >= '2014-03-01']
trend = trend.sort_values('report_date')

# 设置报告日期为索引
trend.set_index('report_date', inplace=True)

# 只取申购金额序列
ts = trend['total_purchase_amt']

# 网格搜索最优p,q（d=1），AIC最小
best_aic = np.inf
best_order = None
max_p = 10
max_q = 10
for p in range(0, max_p+1):
    for q in range(0, max_q+1):
        if p == 0 and q == 0:
            continue
        try:
            model = ARIMA(ts, order=(p,1,q))
            result = model.fit()
            if result.aic < best_aic:
                best_aic = result.aic
                best_order = (p,1,q)
        except Exception as e:
            continue

print(f'最优ARIMA参数(p,1,q)：{best_order}，AIC={best_aic:.2f}')

# 用最优参数重新建模并预测2014-09
model = ARIMA(ts, order=best_order)
model_fit = model.fit()
predict_start = '2014-09-01'
predict_end = '2014-09-30'
pred = model_fit.predict(start=predict_start, end=predict_end, typ='levels')

# 预测2014年9月申购金额
pred_purchase = model_fit.predict(start=predict_start, end=predict_end, typ='levels')

# 预测2014年9月赎回金额（用同样参数对赎回金额建模）
ts_redeem = trend['total_redeem_amt']
model_redeem = ARIMA(ts_redeem, order=best_order)
model_fit_redeem = model_redeem.fit()
pred_redeem = model_fit_redeem.predict(start=predict_start, end=predict_end, typ='levels')

# 输出预测结果
print('2014年9月每日申购金额预测：')
print(pred_purchase)
print(f'2014年9月申购金额总和预测：{pred_purchase.sum():.2f}')
print('2014年9月每日赎回金额预测：')
print(pred_redeem)
print(f'2014年9月赎回金额总和预测：{pred_redeem.sum():.2f}')

# 合并预测结果，写入csv
result_df = pd.DataFrame({
    'report_date': pred_purchase.index.strftime('%Y%m%d'),  # 修改为不带横杠
    'purchase': pred_purchase.values,
    'redeem': pred_redeem.values
})
result_df.to_csv('predict_201409.csv', index=False, encoding='utf-8')
print('预测结果已写入 predict_201409.csv')

# 可选：将预测结果与历史数据一起画图
plt.figure(figsize=(12, 6))
ts.plot(label='历史申购金额')
pred_purchase.plot(label='2014年9月申购预测', style='--')
pred_redeem.plot(label='2014年9月赎回预测', style=':')
plt.xlabel('报告日期')
plt.ylabel('金额')
plt.title('申购与赎回金额历史与2014年9月预测')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# 对申购金额和赎回金额做ADF检验
print('===== ADF检验：申购金额原序列 =====')
adf_purchase = adfuller(ts)
print(f'ADF统计量: {adf_purchase[0]:.4f}, p值: {adf_purchase[1]:.4f}')
print('临界值:', adf_purchase[4])

print('===== ADF检验：申购金额一阶差分 =====')
adf_purchase_diff = adfuller(ts.diff().dropna())
print(f'ADF统计量: {adf_purchase_diff[0]:.4f}, p值: {adf_purchase_diff[1]:.4f}')
print('临界值:', adf_purchase_diff[4])

print('===== ADF检验：赎回金额原序列 =====')
adf_redeem = adfuller(ts_redeem)
print(f'ADF统计量: {adf_redeem[0]:.4f}, p值: {adf_redeem[1]:.4f}')
print('临界值:', adf_redeem[4])

print('===== ADF检验：赎回金额一阶差分 =====')
adf_redeem_diff = adfuller(ts_redeem.diff().dropna())
print(f'ADF统计量: {adf_redeem_diff[0]:.4f}, p值: {adf_redeem_diff[1]:.4f}')
print('临界值:', adf_redeem_diff[4]) 