import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from matplotlib import font_manager

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ----------------------
# 读取数据
# ----------------------
file_path = 'user_balance_table.csv'
df = pd.read_csv(file_path, encoding='utf-8')
df['report_date'] = pd.to_datetime(df['report_date'], format='%Y%m%d')
df = df[df['report_date'] >= '2014-03-01']
df = df.sort_values('report_date').set_index('report_date')

ts_purchase = df['total_purchase_amt']
ts_redeem = df['total_redeem_amt']

# ----------------------
# 滑动统计特征
# ----------------------
window_size = 7  # 可调整滑动窗口长度

def rolling_features(ts):
    ts_mean = ts.rolling(window=window_size).mean()
    ts_median = ts.rolling(window=window_size).median()
    # 临近加权平均，离预测日期越近权重越大
    weights = np.arange(1, window_size+1)
    ts_weighted = ts.rolling(window=window_size).apply(lambda x: np.sum(x*weights)/weights.sum(), raw=True)
    return ts_mean, ts_median, ts_weighted

purchase_mean, purchase_median, purchase_weighted = rolling_features(ts_purchase)
redeem_mean, redeem_median, redeem_weighted = rolling_features(ts_redeem)

# ----------------------
# 网格搜索ARIMA参数 (p,d,q)
# ----------------------
def select_arima_order(ts, max_p=5, max_q=5):
    best_aic = np.inf
    best_order = None
    for p in range(max_p+1):
        for q in range(max_q+1):
            if p==0 and q==0:
                continue
            try:
                model = ARIMA(ts, order=(p,1,q))
                result = model.fit()
                if result.aic < best_aic:
                    best_aic = result.aic
                    best_order = (p,1,q)
            except:
                continue
    return best_order

best_order_purchase = select_arima_order(ts_purchase)
best_order_redeem = select_arima_order(ts_redeem)
print(f'最优申购ARIMA参数：{best_order_purchase}')
print(f'最优赎回ARIMA参数：{best_order_redeem}')

# ----------------------
# 滚动预测函数
# ----------------------
def rolling_arima_predict(ts, best_order, start_date, end_date, mean_ts, median_ts, weighted_ts):
    history = ts[:start_date].copy().tolist()
    predictions = []
    dates = pd.date_range(start=start_date, end=end_date)
    
    for date in dates:
        model = ARIMA(history, order=best_order)
        model_fit = model.fit()
        arima_pred = model_fit.forecast()[0]
        
        # 融合滑动特征（加权平均）
        try:
            mean_val = mean_ts[date]
            median_val = median_ts[date]
            weighted_val = weighted_ts[date]
            final_pred = 0.6*arima_pred + 0.2*mean_val + 0.2*median_val  # 可调整权重
        except:
            final_pred = arima_pred  # 若滑动特征为空，则只用ARIMA
        
        predictions.append(final_pred)
        history.append(final_pred)
    
    return pd.Series(predictions, index=dates)

# ----------------------
# 预测2014-09
# ----------------------
predict_start = '2014-09-01'
predict_end = '2014-09-30'

pred_purchase = rolling_arima_predict(ts_purchase, best_order_purchase, predict_start, predict_end,
                                      purchase_mean, purchase_median, purchase_weighted)
pred_redeem = rolling_arima_predict(ts_redeem, best_order_redeem, predict_start, predict_end,
                                   redeem_mean, redeem_median, redeem_weighted)

# ----------------------
# 输出结果
# ----------------------
print('2014年9月每日申购预测：')
print(pred_purchase)
print('2014年9月申购总和预测：', pred_purchase.sum())

print('2014年9月每日赎回预测：')
print(pred_redeem)
print('2014年9月赎回总和预测：', pred_redeem.sum())

# 保存结果
result_df = pd.DataFrame({
    'report_date': pred_purchase.index.strftime('%Y%m%d'),
    'purchase': pred_purchase.values,
    'redeem': pred_redeem.values
})
result_df.to_csv('predict_201409_arima_enhanced.csv', index=False, encoding='utf-8')

# ----------------------
# 可视化
# ----------------------
plt.figure(figsize=(12,6))
ts_purchase.plot(label='历史申购金额')
pred_purchase.plot(label='2014年9月申购预测', style='--')
pred_redeem.plot(label='2014年9月赎回预测', style=':')
plt.xlabel('报告日期')
plt.ylabel('金额')
plt.title('申购与赎回金额历史与2014年9月预测（增强ARIMA）')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
