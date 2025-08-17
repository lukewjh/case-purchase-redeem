import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
import warnings
warnings.filterwarnings('ignore')
from statsmodels.tsa.arima.model import ARIMA
from matplotlib import font_manager, rcParams
import numpy as np
from statsmodels.tsa.stattools import adfuller
from statsmodels.tools.sm_exceptions import ValueWarning
from sklearn.metrics import mean_absolute_error

warnings.filterwarnings('ignore', category=ValueWarning)

# 设置matplotlib显示中文和负号
try:
    font_path="/System/Library/AssetsV2/com_apple_MobileAsset_Font7/3419f2a427639ad8c8e139149a287865a90fa17e.asset/AssetData/PingFang.ttc"
    rcParams['font.sans-serif'] = [font_manager.FontProperties(fname=font_path).get_name()]
except:
    try:
        rcParams['font.sans-serif'] = ['SimHei']
    except:
        pass
rcParams['axes.unicode_minus'] = False

# 读取CSV文件
file_path = 'user_balance_table.csv'
df = pd.read_csv(file_path, encoding='utf-8')

# 数据预处理
print("===== 数据预处理 =====")
trend = df.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum().reset_index()
trend['report_date'] = pd.to_datetime(trend['report_date'], format='%Y%m%d')
trend = trend[trend['report_date'] >= '2014-03-01']
trend = trend.sort_values('report_date')
trend.set_index('report_date', inplace=True)

# 数据平滑处理 - 减少噪声
ts_original = trend['total_purchase_amt']
ts_redeem_original = trend['total_redeem_amt']

# 使用移动平均平滑数据
window = 3
ts = ts_original.rolling(window=window, center=True).mean().dropna()
ts_redeem = ts_redeem_original.rolling(window=window, center=True).mean().dropna()

print(f"原始数据点数: 申购{len(ts_original)}, 赎回{len(ts_redeem_original)}")
print(f"平滑后数据点数: 申购{len(ts)}, 赎回{len(ts_redeem)}")

# 改进的参数搜索
def find_best_arima_params_improved(ts, max_p=4, max_d=2, max_q=4):
    """
    改进的ARIMA参数搜索
    """
    best_aic = np.inf
    best_order = None
    best_model = None
    
    print(f"正在搜索最优ARIMA参数...")
    
    # 优先测试一些常用的参数组合
    priority_orders = [(1,1,1), (2,1,2), (1,1,2), (2,1,1), (0,1,1), (1,0,1)]
    
    # 测试优先参数组合
    for order in priority_orders:
        p, d, q = order
        if p <= max_p and d <= max_d and q <= max_q:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = ARIMA(ts, order=(p, d, q))
                    fitted_model = model.fit()
                    
                    if fitted_model.aic < best_aic:
                        best_aic = fitted_model.aic
                        best_order = (p, d, q)
                        best_model = fitted_model
            except Exception as e:
                continue
    
    # 如果没有找到合适的，再进行完整搜索
    if best_order is None:
        for p in range(0, max_p + 1):
            for d in range(0, min(max_d + 1, 3)):
                for q in range(0, max_q + 1):
                    if p == 0 and d == 0 and q == 0:
                        continue
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            model = ARIMA(ts, order=(p, d, q))
                            fitted_model = model.fit()
                            
                            if fitted_model.aic < best_aic:
                                best_aic = fitted_model.aic
                                best_order = (p, d, q)
                                best_model = fitted_model
                    except Exception as e:
                        continue
    
    return best_order, best_aic, best_model

# 简单的混合预测方法
def hybrid_forecast(ts, n_periods=30):
    """
    简单混合预测：趋势 + 均值回归
    """
    if len(ts) < 5:
        return np.full(n_periods, ts.mean())
    
    # 计算趋势
    x = np.arange(len(ts))
    slope, intercept = np.polyfit(x, ts.values, 1)
    trend_forecast = intercept + slope * np.arange(len(ts), len(ts) + n_periods)
    
    # 均值回归项
    long_term_mean = ts.mean()
    mean_reversion = long_term_mean + (trend_forecast - long_term_mean) * 0.8
    
    # 结合趋势和均值回归
    final_forecast = trend_forecast * 0.6 + mean_reversion * 0.4
    
    return final_forecast

# 时间序列预测函数
def robust_forecast(ts, forecast_periods=30):
    """
    稳健的预测函数
    """
    try:
        # 方法1: ARIMA预测
        best_order, best_aic, best_model = find_best_arima_params_improved(ts)
        if best_model is not None:
            arima_forecast = best_model.forecast(steps=forecast_periods)
            print(f"ARIMA参数: {best_order}, AIC: {best_aic:.2f}")
        else:
            raise Exception("ARIMA模型拟合失败")
    except Exception as e:
        print(f"ARIMA预测使用默认参数: {e}")
        try:
            model = ARIMA(ts, order=(1, 1, 1))
            fitted_model = model.fit()
            arima_forecast = fitted_model.forecast(steps=forecast_periods)
        except:
            arima_forecast = np.full(forecast_periods, ts.mean())
    
    # 方法2: 简单趋势预测
    try:
        if len(ts) >= 10:
            # 使用最近10个点计算趋势
            recent_data = ts.tail(10)
            x = np.arange(len(recent_data))
            slope, intercept = np.polyfit(x, recent_data.values, 1)
            trend_forecast = recent_data.iloc[-1] + slope * np.arange(1, forecast_periods + 1)
        else:
            trend_forecast = np.full(forecast_periods, ts.mean())
    except:
        trend_forecast = np.full(forecast_periods, ts.mean())
    
    # 方法3: 移动平均预测
    try:
        if len(ts) >= 7:
            ma_forecast = np.full(forecast_periods, ts.tail(7).mean())
        else:
            ma_forecast = np.full(forecast_periods, ts.mean())
    except:
        ma_forecast = np.full(forecast_periods, ts.mean())
    
    # 综合预测（简单平均）
    final_forecast = (arima_forecast + trend_forecast + ma_forecast) / 3
    
    # 确保预测值合理（非负）
    final_forecast = np.maximum(final_forecast, 0)
    
    return final_forecast

# 执行预测
predict_start = '2014-09-01'
predict_end = '2014-09-30'
forecast_periods = len(pd.date_range(start=predict_start, end=predict_end, freq='D'))

print("===== 开始预测 =====")

# 申购金额预测
print("申购金额预测中...")
purchase_forecast = robust_forecast(ts, forecast_periods)

# 赎回金额预测
print("赎回金额预测中...")
redeem_forecast = robust_forecast(ts_redeem, forecast_periods)

# 创建预测时间序列
forecast_dates = pd.date_range(start=predict_start, end=predict_end, freq='D')
pred_purchase = pd.Series(purchase_forecast, index=forecast_dates)
pred_redeem = pd.Series(redeem_forecast, index=forecast_dates)

# 输出预测结果
print("\n===== 最终预测结果 =====")
print('2014年9月每日申购金额预测：')
for date, value in pred_purchase.items():
    print(f"  {date.strftime('%Y-%m-%d')}: {value:.2f}")

print(f'\n2014年9月申购金额总和预测：{pred_purchase.sum():.2f}')

print('\n2014年9月每日赎回金额预测：')
for date, value in pred_redeem.items():
    print(f"  {date.strftime('%Y-%m-%d')}: {value:.2f}")

print(f'\n2014年9月赎回金额总和预测：{pred_redeem.sum():.2f}')

# 保存预测结果
result_df = pd.DataFrame({
    'report_date': pred_purchase.index.strftime('%Y%m%d'),
    'purchase': pred_purchase.values,
    'redeem': pred_redeem.values
})
result_df.to_csv('predict_201409.csv', index=False, encoding='utf-8-sig')
print('\n预测结果已写入 predict_201409.csv')

# 简化且稳定的可视化
plt.figure(figsize=(20, 12))

# 1. 申购金额历史 + 预测
plt.subplot(2, 2, 1)
ts_original.plot(label='原始申购金额', color='lightblue', alpha=0.7, linewidth=1)
ts.plot(label='平滑后申购金额', color='blue', linewidth=2)
pred_purchase.plot(label='2014年9月预测', color='red', linewidth=3, linestyle='--')
plt.xlabel('日期')
plt.ylabel('金额')
plt.title('申购金额历史趋势与预测')
plt.legend()
plt.grid(True, alpha=0.3)

# 2. 赎回金额历史 + 预测
plt.subplot(2, 2, 2)
ts_redeem_original.plot(label='原始赎回金额', color='lightgreen', alpha=0.7, linewidth=1)
ts_redeem.plot(label='平滑后赎回金额', color='green', linewidth=2)
pred_redeem.plot(label='2014年9月预测', color='orange', linewidth=3, linestyle='--')
plt.xlabel('日期')
plt.ylabel('金额')
plt.title('赎回金额历史趋势与预测')
plt.legend()
plt.grid(True, alpha=0.3)

# 3. 预测值分布 - 申购
plt.subplot(2, 2, 3)
days = range(1, len(pred_purchase)+1)
plt.bar(days, pred_purchase.values, color='red', alpha=0.7, label='申购预测')
plt.xlabel('9月份日期')
plt.ylabel('预测金额')
plt.title('2014年9月申购金额预测分布')
plt.grid(True, alpha=0.3)
plt.legend()

# 4. 净流入预测
plt.subplot(2, 2, 4)
net_flow = pred_purchase - pred_redeem
plt.bar(range(1, len(net_flow)+1), net_flow.values, color='purple', alpha=0.7)
plt.xlabel('9月份日期')
plt.ylabel('净流入金额')
plt.title('2014年9月资金净流入预测')
plt.axhline(y=0, color='black', linestyle='-', alpha=0.5)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('prediction_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# 模型信息总结
print("\n===== 预测总结 =====")
print(f"预测期间: {predict_start} 到 {predict_end}")
print(f"预测天数: {len(pred_purchase)}")
print(f"申购金额预测总和: {pred_purchase.sum():.2f}")
print(f"赎回金额预测总和: {pred_redeem.sum():.2f}")
print(f"净流入预测总和: {pred_purchase.sum() - pred_redeem.sum():.2f}")

# 预测统计信息
print(f"\n申购金额预测统计:")
print(f"  平均值: {pred_purchase.mean():.2f}")
print(f"  最大值: {pred_purchase.max():.2f}")
print(f"  最小值: {pred_purchase.min():.2f}")

print(f"\n赎回金额预测统计:")
print(f"  平均值: {pred_redeem.mean():.2f}")
print(f"  最大值: {pred_redeem.max():.2f}")
print(f"  最小值: {pred_redeem.min():.2f}")

# 与历史数据对比
print(f"\n与历史数据对比:")
print(f"历史申购金额平均: {ts.mean():.2f}")
print(f"历史赎回金额平均: {ts_redeem.mean():.2f}")
print(f"预测申购金额平均: {pred_purchase.mean():.2f}")
print(f"预测赎回金额平均: {pred_redeem.mean():.2f}")
