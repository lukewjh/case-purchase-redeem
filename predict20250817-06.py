import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
import warnings
warnings.filterwarnings('ignore')
from statsmodels.tsa.arima.model import ARIMA
from matplotlib import font_manager, rcParams
import numpy as np
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.preprocessing import MinMaxScaler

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

# 原始时间序列
ts_purchase = trend['total_purchase_amt']
ts_redeem = trend['total_redeem_amt']

print(f"数据时间范围: {ts_purchase.index.min()} 到 {ts_purchase.index.max()}")
print(f"申购数据点数: {len(ts_purchase)}")
print(f"赎回数据点数: {len(ts_redeem)}")

# 高级预测函数 - 基于模式识别
def advanced_forecast(ts, forecast_periods=30, series_name=""):
    """
    高级预测函数：结合多种方法提高准确性
    """
    print(f"正在为{series_name}进行高级预测...")
    
    # 1. 趋势分析
    if len(ts) >= 14:
        # 计算不同时间窗口的趋势
        short_term_trend = (ts.iloc[-1] - ts.iloc[-7]) / 7  # 最近一周
        medium_term_trend = (ts.iloc[-1] - ts.iloc[-14]) / 14  # 最近两周
        long_term_trend = (ts.iloc[-1] - ts.iloc[0]) / len(ts)  # 整体趋势
        
        # 加权趋势
        weighted_trend = (short_term_trend * 0.5 + medium_term_trend * 0.3 + long_term_trend * 0.2)
    else:
        weighted_trend = 0
    
    # 2. 周期性分析（每周模式）
    if len(ts) >= 14:
        # 提取最近一周的模式
        weekly_pattern = []
        for i in range(1, 8):
            if len(ts) >= i * 7:
                week_data = ts.iloc[-i*7:-(i-1)*7] if i > 1 else ts.iloc[-i*7:]
                weekly_pattern.append(week_data.values)
        
        if weekly_pattern:
            # 计算平均每周模式
            max_len = min([len(p) for p in weekly_pattern])
            weekly_pattern = [p[:max_len] for p in weekly_pattern if len(p) >= max_len]
            if weekly_pattern:
                avg_weekly_pattern = np.mean(weekly_pattern, axis=0)
            else:
                avg_weekly_pattern = np.full(7, ts.mean())
        else:
            avg_weekly_pattern = np.full(7, ts.mean())
    else:
        avg_weekly_pattern = np.full(7, ts.mean())
    
    # 3. 均值回归分析
    recent_mean = ts.iloc[-7:].mean() if len(ts) >= 7 else ts.mean()
    overall_mean = ts.mean()
    mean_reversion_factor = 0.3  # 均值回归强度
    
    # 4. 波动性分析
    recent_std = ts.iloc[-7:].std() if len(ts) >= 7 else ts.std()
    overall_std = ts.std()
    
    # 5. 生成预测
    forecasts = []
    last_value = ts.iloc[-1]
    
    for i in range(1, forecast_periods + 1):
        # 基础趋势预测
        trend_component = last_value + weighted_trend * i
        
        # 周期性成分
        day_of_week = (len(ts) + i - 1) % 7
        if day_of_week < len(avg_weekly_pattern):
            seasonal_component = avg_weekly_pattern[day_of_week]
        else:
            seasonal_component = avg_weekly_pattern[-1]
        
        # 均值回归成分
        mean_reversion_component = overall_mean + (trend_component - overall_mean) * (1 - mean_reversion_factor)
        
        # 综合预测
        final_forecast = (trend_component * 0.4 + 
                         seasonal_component * 0.3 + 
                         mean_reversion_component * 0.3)
        
        # 添加合理的随机波动
        if recent_std > 0:
            noise = np.random.normal(0, recent_std * 0.1)
            final_forecast += noise
        
        # 确保预测值合理
        final_forecast = max(0, final_forecast)  # 非负约束
        forecasts.append(final_forecast)
    
    return np.array(forecasts)

# 改进的ARIMA预测（更稳定）
def stable_arima_forecast(ts, forecast_periods=30):
    """
    稳定的ARIMA预测
    """
    try:
        # 尝试几个稳定的参数组合
        orders_to_try = [(1,1,1), (2,1,2), (1,1,2), (0,1,1), (1,0,0)]
        best_forecast = None
        best_aic = np.inf
        
        for order in orders_to_try:
            try:
                model = ARIMA(ts, order=order)
                fitted_model = model.fit()
                if fitted_model.aic < best_aic:
                    best_aic = fitted_model.aic
                    best_forecast = fitted_model.forecast(steps=forecast_periods)
            except:
                continue
        
        if best_forecast is not None:
            return np.array(best_forecast)
        else:
            # 如果都失败，使用简单方法
            return np.full(forecast_periods, ts.iloc[-1])
    except:
        return np.full(forecast_periods, ts.mean())

# 综合预测函数
def ensemble_forecast(ts, forecast_periods=30, series_name=""):
    """
    集成预测：结合多种方法
    """
    # 方法1: 高级模式识别
    forecast1 = advanced_forecast(ts, forecast_periods, series_name)
    
    # 方法2: 稳定ARIMA
    forecast2 = stable_arima_forecast(ts, forecast_periods)
    
    # 方法3: 简单趋势 + 季节性
    if len(ts) >= 7:
        recent_trend = (ts.iloc[-1] - ts.iloc[-7]) / 7
        base_value = ts.iloc[-1]
        forecast3 = base_value + recent_trend * np.arange(1, forecast_periods + 1)
        
        # 添加季节性
        seasonal_pattern = ts.iloc[-7:].values if len(ts) >= 7 else np.full(7, ts.mean())
        for i in range(len(forecast3)):
            day_idx = i % len(seasonal_pattern)
            seasonal_adjustment = seasonal_pattern[day_idx] - ts.mean()
            forecast3[i] += seasonal_adjustment * 0.5
    else:
        forecast3 = np.full(forecast_periods, ts.mean())
    
    # 集成（加权平均）
    # 根据历史表现调整权重
    weights = [0.4, 0.3, 0.3]  # 可以根据验证结果调整
    
    final_forecast = (forecast1 * weights[0] + 
                     forecast2 * weights[1] + 
                     forecast3 * weights[2])
    
    # 确保非负
    final_forecast = np.maximum(final_forecast, 0)
    
    return final_forecast

# 数据验证和调整
def validate_and_adjust_forecast(original_ts, forecast_values, forecast_dates):
    """
    验证和调整预测结果，使其更合理
    """
    # 基于历史数据范围进行调整
    historical_mean = original_ts.mean()
    historical_std = original_ts.std()
    
    # 设置合理的上下限
    lower_bound = max(0, historical_mean - 3 * historical_std)
    upper_bound = historical_mean + 3 * historical_std
    
    # 调整极端值
    adjusted_forecast = np.clip(forecast_values, lower_bound, upper_bound)
    
    return adjusted_forecast

# 执行预测
predict_start = '2014-09-01'
predict_end = '2014-09-30'
forecast_periods = len(pd.date_range(start=predict_start, end=predict_end, freq='D'))

print("===== 开始高级预测 =====")

# 申购金额预测
print("正在进行申购金额预测...")
purchase_forecast = ensemble_forecast(ts_purchase, forecast_periods, "申购金额")

# 赎回金额预测
print("正在进行赎回金额预测...")
redeem_forecast = ensemble_forecast(ts_redeem, forecast_periods, "赎回金额")

# 创建预测时间序列
forecast_dates = pd.date_range(start=predict_start, end=predict_end, freq='D')

# 验证和调整预测结果
purchase_forecast = validate_and_adjust_forecast(ts_purchase, purchase_forecast, forecast_dates)
redeem_forecast = validate_and_adjust_forecast(ts_redeem, redeem_forecast, forecast_dates)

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

# 详细的可视化分析
plt.figure(figsize=(20, 16))

# 1. 申购金额历史趋势 + 预测（完整视图）
plt.subplot(3, 2, 1)
ts_purchase.plot(label='申购金额历史数据', color='blue', linewidth=2, alpha=0.8)
pred_purchase.plot(label='2014年9月预测', color='red', linewidth=3, linestyle='--')
plt.xlabel('日期')
plt.ylabel('金额')
plt.title('申购金额历史趋势与未来预测')
plt.legend()
plt.grid(True, alpha=0.3)

# 2. 赎回金额历史趋势 + 预测（完整视图）
plt.subplot(3, 2, 2)
ts_redeem.plot(label='赎回金额历史数据', color='green', linewidth=2, alpha=0.8)
pred_redeem.plot(label='2014年9月预测', color='orange', linewidth=3, linestyle='--')
plt.xlabel('日期')
plt.ylabel('金额')
plt.title('赎回金额历史趋势与未来预测')
plt.legend()
plt.grid(True, alpha=0.3)

# 3. 最近30天详细视图 + 预测延伸
plt.subplot(3, 2, 3)
recent_purchase = ts_purchase.tail(30)
recent_purchase.plot(label='近期申购金额', color='blue', linewidth=2)
# 连接最后一个历史点和预测开始点
connection_point = pd.Series([recent_purchase.iloc[-1], pred_purchase.iloc[0]], 
                           index=[recent_purchase.index[-1], pred_purchase.index[0]])
connection_point.plot(color='blue', linewidth=1, alpha=0.5)
pred_purchase.plot(label='未来预测', color='red', linewidth=3, linestyle='--')
plt.xlabel('日期')
plt.ylabel('金额')
plt.title('近期申购金额与未来预测')
plt.legend()
plt.grid(True, alpha=0.3)

# 4. 最近30天详细视图 + 赎回预测延伸
plt.subplot(3, 2, 4)
recent_redeem = ts_redeem.tail(30)
recent_redeem.plot(label='近期赎回金额', color='green', linewidth=2)
# 连接最后一个历史点和预测开始点
connection_point_redeem = pd.Series([recent_redeem.iloc[-1], pred_redeem.iloc[0]], 
                                  index=[recent_redeem.index[-1], pred_redeem.index[0]])
connection_point_redeem.plot(color='green', linewidth=1, alpha=0.5)
pred_redeem.plot(label='未来预测', color='orange', linewidth=3, linestyle='--')
plt.xlabel('日期')
plt.ylabel('金额')
plt.title('近期赎回金额与未来预测')
plt.legend()
plt.grid(True, alpha=0.3)

# 5. 预测值分布柱状图
plt.subplot(3, 2, 5)
days = range(1, len(pred_purchase)+1)
plt.bar(days, pred_purchase.values, color='red', alpha=0.7, width=0.6, label='申购预测')
plt.xlabel('9月份日期')
plt.ylabel('预测金额')
plt.title('2014年9月申购金额预测分布')
plt.grid(True, alpha=0.3)
plt.legend()

# 6. 净流入预测
plt.subplot(3, 2, 6)
net_flow = pred_purchase - pred_redeem
plt.bar(range(1, len(net_flow)+1), net_flow.values, color='purple', alpha=0.7, width=0.6)
plt.xlabel('9月份日期')
plt.ylabel('净流入金额')
plt.title('2014年9月资金净流入预测')
plt.axhline(y=0, color='black', linestyle='-', alpha=0.5, linewidth=1)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('advanced_prediction_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# 预测质量分析
print("\n===== 预测质量分析 =====")

# 计算预测的统计特征
print("申购金额预测统计:")
print(f"  预测平均值: {pred_purchase.mean():.2f}")
print(f"  历史平均值: {ts_purchase.mean():.2f}")
print(f"  预测标准差: {pred_purchase.std():.2f}")
print(f"  历史标准差: {ts_purchase.std():.2f}")
print(f"  预测趋势: {(pred_purchase.iloc[-1] - pred_purchase.iloc[0]) / len(pred_purchase):.2f}")

print("\n赎回金额预测统计:")
print(f"  预测平均值: {pred_redeem.mean():.2f}")
print(f"  历史平均值: {ts_redeem.mean():.2f}")
print(f"  预测标准差: {pred_redeem.std():.2f}")
print(f"  历史标准差: {ts_redeem.std():.2f}")
print(f"  预测趋势: {(pred_redeem.iloc[-1] - pred_redeem.iloc[0]) / len(pred_redeem):.2f}")

# 预测合理性检查
print("\n===== 预测合理性检查 =====")
purchase_change_rate = abs(pred_purchase.mean() - ts_purchase.mean()) / ts_purchase.mean() * 100
redeem_change_rate = abs(pred_redeem.mean() - ts_redeem.mean()) / ts_redeem.mean() * 100

print(f"申购金额预测相对历史变化: {purchase_change_rate:.1f}%")
print(f"赎回金额预测相对历史变化: {redeem_change_rate:.1f}%")

if purchase_change_rate < 50 and redeem_change_rate < 50:
    print("✅ 预测在合理范围内")
else:
    print("⚠️  预测变化较大，请注意验证")

print(f"\n===== 最终预测总结 =====")
print(f"预测期间: 2014年9月1日 - 2014年9月30日")
print(f"申购金额总预测: {pred_purchase.sum():,.2f}")
print(f"赎回金额总预测: {pred_redeem.sum():,.2f}")
print(f"净流入总预测: {pred_purchase.sum() - pred_redeem.sum():,.2f}")
