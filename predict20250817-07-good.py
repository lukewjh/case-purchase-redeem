import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
import warnings
warnings.filterwarnings('ignore')
from statsmodels.tsa.arima.model import ARIMA
from matplotlib import font_manager, rcParams
import numpy as np
from sklearn.preprocessing import StandardScaler
from scipy import signal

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
print("===== 高精度数据预处理 =====")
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

# 超高精度预测函数
def ultra_precise_forecast(ts, forecast_periods=30, series_name=""):
    """
    超高精度预测函数 - 结合多种先进技术
    """
    print(f"正在进行{series_name}超高精度预测...")
    
    # 1. 多尺度分解预测
    def multi_scale_analysis(data):
        """多尺度分析"""
        if len(data) < 20:
            return data.mean(), 0, np.std(data)
        
        # 短期趋势 (最近7天)
        short_trend = (data.iloc[-1] - data.iloc[-min(7, len(data))]) / min(7, len(data))
        
        # 中期趋势 (最近14天)
        mid_trend = (data.iloc[-1] - data.iloc[-min(14, len(data))]) / min(14, len(data))
        
        # 长期趋势 (整体)
        long_trend = (data.iloc[-1] - data.iloc[0]) / len(data)
        
        # 加权趋势
        weighted_trend = short_trend * 0.5 + mid_trend * 0.3 + long_trend * 0.2
        
        current_level = data.iloc[-1]
        volatility = data.std()
        
        return current_level, weighted_trend, volatility
    
    # 2. 智能周期性检测
    def detect_cycles(data):
        """智能周期性检测"""
        if len(data) < 14:
            return 7  # 默认周周期
        
        # 自相关分析检测周期
        try:
            autocorr = [np.corrcoef(data.iloc[:-i], data.iloc[i:])[0,1] for i in range(1, min(15, len(data)//2))]
            if len(autocorr) > 0:
                # 找到自相关峰值
                peaks = []
                for i in range(1, len(autocorr)-1):
                    if autocorr[i] > autocorr[i-1] and autocorr[i] > autocorr[i+1] and autocorr[i] > 0.1:
                        peaks.append((i+1, autocorr[i]))
                
                if peaks:
                    # 返回最强周期
                    peaks.sort(key=lambda x: x[1], reverse=True)
                    return min(peaks[0][0], 14)
        except:
            pass
        
        return 7  # 默认周周期
    
    # 3. 动态权重调整
    def calculate_dynamic_weights(data):
        """根据数据特征动态调整预测权重"""
        data_length = len(data)
        volatility = data.std() / (data.mean() + 1e-8)  # 变异系数
        
        if data_length < 20:
            # 数据少时更依赖简单方法
            return [0.3, 0.4, 0.3]
        elif volatility > 1.0:
            # 高波动时更依赖趋势方法
            return [0.4, 0.3, 0.3]
        else:
            # 正常情况均衡分配
            return [0.35, 0.35, 0.3]
    
    # 执行分析
    current_level, trend_component, volatility = multi_scale_analysis(ts)
    cycle_length = detect_cycles(ts)
    weights = calculate_dynamic_weights(ts)
    
    print(f"  当前水平: {current_level:.2f}")
    print(f"  趋势成分: {trend_component:.2f}")
    print(f"  周期长度: {cycle_length}天")
    print(f"  权重分配: {weights}")
    
    # 方法1: 趋势+周期性预测
    def trend_cycle_forecast():
        forecasts = []
        base_level = current_level
        
        # 提取周期性模式
        if len(ts) >= cycle_length:
            cycle_pattern = ts.iloc[-cycle_length:].values
        else:
            cycle_pattern = np.full(cycle_length, ts.mean())
        
        for i in range(1, forecast_periods + 1):
            # 趋势成分
            trend_value = base_level + trend_component * i
            
            # 周期性成分
            cycle_idx = (len(ts) + i - 1) % cycle_length
            cycle_value = cycle_pattern[cycle_idx]
            cycle_adjustment = cycle_value - np.mean(cycle_pattern)
            
            # 综合预测
            forecast_value = trend_value + cycle_adjustment * 0.5
            forecasts.append(max(0, forecast_value))
        
        return np.array(forecasts)
    
    # 方法2: 均值回归预测
    def mean_reversion_forecast():
        forecasts = []
        long_term_mean = ts.mean()
        recent_mean = ts.iloc[-min(7, len(ts)):].mean()
        
        for i in range(1, forecast_periods + 1):
            # 均值回归强度随时间递减
            reversion_strength = max(0.1, 0.5 * (1 - i/forecast_periods))
            
            # 当前预测位置
            if i == 1:
                current_pred = current_level
            else:
                current_pred = forecasts[-1]
            
            # 均值回归调整
            target_mean = recent_mean * 0.7 + long_term_mean * 0.3
            adjustment = (target_mean - current_pred) * reversion_strength
            forecast_value = current_pred + adjustment
            
            forecasts.append(max(0, forecast_value))
        
        return np.array(forecasts)
    
    # 方法3: 加权移动平均预测
    def wma_forecast():
        if len(ts) < 5:
            return np.full(forecast_periods, ts.mean())
        
        # 计算加权移动平均权重
        window = min(10, len(ts))
        weights = np.exp(-np.arange(window) * 0.2)  # 指数衰减权重
        weights = weights / np.sum(weights)
        
        # 计算加权平均
        recent_values = ts.iloc[-window:].values
        weighted_avg = np.sum(recent_values * weights)
        
        # 简单线性外推
        if len(ts) >= 5:
            recent_trend = (ts.iloc[-1] - ts.iloc[-min(5, len(ts))]) / min(5, len(ts))
        else:
            recent_trend = 0
        
        forecasts = []
        for i in range(1, forecast_periods + 1):
            forecast_value = weighted_avg + recent_trend * i * 0.7
            forecasts.append(max(0, forecast_value))
        
        return np.array(forecasts)
    
    # 执行三种预测方法
    forecast1 = trend_cycle_forecast()
    forecast2 = mean_reversion_forecast()
    forecast3 = wma_forecast()
    
    # 集成预测
    final_forecast = (forecast1 * weights[0] + 
                     forecast2 * weights[1] + 
                     forecast3 * weights[2])
    
    # 添加智能噪声（基于历史波动性）
    if volatility > 0 and len(ts) >= 10:
        noise_level = volatility * 0.1
        noise = np.random.normal(0, noise_level, forecast_periods)
        # 平滑噪声
        noise = np.convolve(noise, np.ones(3)/3, mode='same')
        final_forecast = final_forecast + noise
    
    # 最终约束
    final_forecast = np.maximum(final_forecast, 0)  # 非负约束
    
    return final_forecast

# 智能异常值处理
def smart_outlier_handling(ts):
    """
    智能异常值处理
    """
    if len(ts) < 10:
        return ts
    
    # 计算滚动统计
    rolling_mean = ts.rolling(window=min(7, len(ts)), center=True).mean()
    rolling_std = ts.rolling(window=min(7, len(ts)), center=True).std()
    
    # 识别异常值（超过2个标准差）
    z_scores = np.abs(ts - rolling_mean) / (rolling_std + 1e-8)
    outlier_mask = z_scores > 2.0
    
    # 用移动平均替换异常值
    cleaned_ts = ts.copy()
    cleaned_ts[outlier_mask] = rolling_mean[outlier_mask]
    
    return cleaned_ts

# 预测置信区间计算
def calculate_confidence_intervals(ts, forecasts, confidence_level=0.8):
    """
    计算预测置信区间
    """
    if len(ts) < 10:
        std_dev = ts.std()
    else:
        # 使用最近的波动性
        recent_std = ts.iloc[-min(10, len(ts)):].std()
        overall_std = ts.std()
        std_dev = (recent_std + overall_std) / 2
    
    # 计算置信区间
    z_score = 1.28 if confidence_level == 0.8 else 1.96  # 80% or 95% 置信度
    margin_error = z_score * std_dev
    
    upper_bound = forecasts + margin_error
    lower_bound = np.maximum(0, forecasts - margin_error)
    
    return lower_bound, upper_bound

# 执行高精度预测
predict_start = '2014-09-01'
predict_end = '2014-09-30'
forecast_periods = len(pd.date_range(start=predict_start, end=predict_end, freq='D'))

print("===== 开始超高精度预测 =====")

# 数据清洗
ts_purchase_clean = smart_outlier_handling(ts_purchase)
ts_redeem_clean = smart_outlier_handling(ts_redeem)

# 申购金额高精度预测
print("正在进行申购金额超高精度预测...")
purchase_forecast = ultra_precise_forecast(ts_purchase_clean, forecast_periods, "申购金额")

# 赎回金额高精度预测
print("正在进行赎回金额超高精度预测...")
redeem_forecast = ultra_precise_forecast(ts_redeem_clean, forecast_periods, "赎回金额")

# 计算置信区间
purchase_lower, purchase_upper = calculate_confidence_intervals(ts_purchase_clean, purchase_forecast)
redeem_lower, redeem_upper = calculate_confidence_intervals(ts_redeem_clean, redeem_forecast)

# 创建预测时间序列
forecast_dates = pd.date_range(start=predict_start, end=predict_end, freq='D')
pred_purchase = pd.Series(purchase_forecast, index=forecast_dates)
pred_redeem = pd.Series(redeem_forecast, index=forecast_dates)

# 输出详细预测结果
print("\n===== 超高精度预测结果 =====")
print('2014年9月每日申购金额预测（含置信区间）：')
for i, (date, value) in enumerate(pred_purchase.items()):
    lower = purchase_lower[i]
    upper = purchase_upper[i]
    print(f"  {date.strftime('%Y-%m-%d')}: {value:.2f} (范围: {lower:.2f} - {upper:.2f})")

print(f'\n2014年9月申购金额总和预测：{pred_purchase.sum():.2f}')

print('\n2014年9月每日赎回金额预测（含置信区间）：')
for i, (date, value) in enumerate(pred_redeem.items()):
    lower = redeem_lower[i]
    upper = redeem_upper[i]
    print(f"  {date.strftime('%Y-%m-%d')}: {value:.2f} (范围: {lower:.2f} - {upper:.2f})")

print(f'\n2014年9月赎回金额总和预测：{pred_redeem.sum():.2f}')

# 保存预测结果
result_df = pd.DataFrame({
    'report_date': pred_purchase.index.strftime('%Y%m%d'),
    'purchase': pred_purchase.values,
    'purchase_lower': purchase_lower,
    'purchase_upper': purchase_upper,
    'redeem': pred_redeem.values,
    'redeem_lower': redeem_lower,
    'redeem_upper': redeem_upper
})
result_df.to_csv('predict_201409_detailed.csv', index=False, encoding='utf-8-sig')
print('\n详细预测结果已写入 predict_201409_detailed.csv')

# 超高精度可视化
plt.figure(figsize=(24, 18))

# 1. 申购金额高精度预测（带置信区间）
plt.subplot(3, 3, 1)
ts_purchase_clean.plot(label='历史申购金额', color='blue', linewidth=2, alpha=0.8)
pred_purchase.plot(label='预测值', color='red', linewidth=3)
plt.fill_between(forecast_dates, purchase_lower, purchase_upper, color='red', alpha=0.2, label='80%置信区间')
plt.xlabel('日期')
plt.ylabel('金额')
plt.title('申购金额高精度预测（含置信区间）')
plt.legend()
plt.grid(True, alpha=0.3)

# 2. 赎回金额高精度预测（带置信区间）
plt.subplot(3, 3, 2)
ts_redeem_clean.plot(label='历史赎回金额', color='green', linewidth=2, alpha=0.8)
pred_redeem.plot(label='预测值', color='orange', linewidth=3)
plt.fill_between(forecast_dates, redeem_lower, redeem_upper, color='orange', alpha=0.2, label='80%置信区间')
plt.xlabel('日期')
plt.ylabel('金额')
plt.title('赎回金额高精度预测（含置信区间）')
plt.legend()
plt.grid(True, alpha=0.3)

# 3. 最近21天详细视图 + 预测
plt.subplot(3, 3, 3)
recent_days = 21
recent_purchase = ts_purchase_clean.tail(recent_days)
recent_purchase.plot(label='近期申购', color='blue', linewidth=2)
# 连接线
connection_dates = [recent_purchase.index[-1], pred_purchase.index[0]]
connection_values = [recent_purchase.iloc[-1], pred_purchase.iloc[0]]
plt.plot(connection_dates, connection_values, color='blue', linewidth=1, alpha=0.5)
pred_purchase.plot(label='未来预测', color='red', linewidth=3)
plt.fill_between(forecast_dates, purchase_lower, purchase_upper, color='red', alpha=0.2)
plt.xlabel('日期')
plt.ylabel('金额')
plt.title('近期申购与未来预测')
plt.legend()
plt.grid(True, alpha=0.3)

# 4. 赎回金额近期详细视图
plt.subplot(3, 3, 4)
recent_redeem = ts_redeem_clean.tail(recent_days)
recent_redeem.plot(label='近期赎回', color='green', linewidth=2)
# 连接线
connection_values_redeem = [recent_redeem.iloc[-1], pred_redeem.iloc[0]]
plt.plot(connection_dates, connection_values_redeem, color='green', linewidth=1, alpha=0.5)
pred_redeem.plot(label='未来预测', color='orange', linewidth=3)
plt.fill_between(forecast_dates, redeem_lower, redeem_upper, color='orange', alpha=0.2)
plt.xlabel('日期')
plt.ylabel('金额')
plt.title('近期赎回与未来预测')
plt.legend()
plt.grid(True, alpha=0.3)

# 5. 预测值分布 + 误差棒
plt.subplot(3, 3, 5)
days = np.arange(1, len(pred_purchase)+1)
plt.errorbar(days, pred_purchase.values, 
             yerr=[pred_purchase.values - purchase_lower, purchase_upper - pred_purchase.values],
             fmt='o-', color='red', capsize=3, capthick=1, linewidth=2, markersize=6)
plt.xlabel('9月份日期')
plt.ylabel('预测金额')
plt.title('申购金额预测分布（含误差范围）')
plt.grid(True, alpha=0.3)

# 6. 赎回预测分布 + 误差棒
plt.subplot(3, 3, 6)
plt.errorbar(days, pred_redeem.values, 
             yerr=[pred_redeem.values - redeem_lower, redeem_upper - pred_redeem.values],
             fmt='o-', color='orange', capsize=3, capthick=1, linewidth=2, markersize=6)
plt.xlabel('9月份日期')
plt.ylabel('预测金额')
plt.title('赎回金额预测分布（含误差范围）')
plt.grid(True, alpha=0.3)

# 7. 净流入预测（含置信区间）
plt.subplot(3, 3, 7)
net_flow = pred_purchase - pred_redeem
net_lower = purchase_lower - redeem_upper  # 保守估计
net_upper = purchase_upper - redeem_lower  # 保守估计
plt.errorbar(days, net_flow.values, 
             yerr=[net_flow.values - net_lower, net_upper - net_flow.values],
             fmt='o-', color='purple', capsize=3, capthick=1, linewidth=2, markersize=6)
plt.xlabel('9月份日期')
plt.ylabel('净流入金额')
plt.title('资金净流入预测（含误差范围）')
plt.axhline(y=0, color='black', linestyle='-', alpha=0.5, linewidth=1)
plt.grid(True, alpha=0.3)

# 8. 预测vs历史对比（比率分析）
plt.subplot(3, 3, 8)
purchase_ratio = pred_purchase.mean() / (ts_purchase_clean.mean() + 1e-8)
redeem_ratio = pred_redeem.mean() / (ts_redeem_clean.mean() + 1e-8)
bars = plt.bar(['申购比率', '赎回比率'], [purchase_ratio, redeem_ratio], 
               color=['red', 'orange'], alpha=0.7)
plt.ylabel('预测/历史平均值')
plt.title('预测与历史对比比率')
plt.axhline(y=1, color='blue', linestyle='--', alpha=0.7, label='基准线(1.0)')
plt.legend()
# 添加数值标签
for i, bar in enumerate(bars):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.2f}', ha='center', va='bottom')

plt.grid(True, alpha=0.3)

# 9. 预测趋势分析
plt.subplot(3, 3, 9)
purchase_trend = (pred_purchase.iloc[-1] - pred_purchase.iloc[0]) / len(pred_purchase)
redeem_trend = (pred_redeem.iloc[-1] - pred_redeem.iloc[0]) / len(pred_redeem)
net_trend = (net_flow.iloc[-1] - net_flow.iloc[0]) / len(net_flow)

trend_labels = ['申购趋势', '赎回趋势', '净流趋势']
trend_values = [purchase_trend, redeem_trend, net_trend]
colors = ['red', 'orange', 'purple']

bars = plt.bar(trend_labels, trend_values, color=colors, alpha=0.7)
plt.ylabel('日均变化量')
plt.title('各项预测趋势分析')
plt.axhline(y=0, color='black', linestyle='-', alpha=0.5)
# 添加数值标签
for i, bar in enumerate(bars):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.2f}', ha='center', va='bottom' if height >= 0 else 'top')

plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('ultra_precise_prediction_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# 超详细的预测分析报告
print("\n" + "="*60)
print("           超高精度预测分析报告")
print("="*60)

# 预测统计摘要
print(f"\n📊 预测统计摘要:")
print(f"   预测期间: 2014年9月1日 - 2014年9月30日 ({forecast_periods}天)")
print(f"   申购金额总预测: {pred_purchase.sum():,.2f}")
print(f"   赎回金额总预测: {pred_redeem.sum():,.2f}")
print(f"   净流入总预测: {pred_purchase.sum() - pred_redeem.sum():,.2f}")

# 日均预测
print(f"\n📈 日均预测:")
print(f"   申购金额日均: {pred_purchase.mean():,.2f}")
print(f"   赎回金额日均: {pred_redeem.mean():,.2f}")
print(f"   净流入日均: {net_flow.mean():,.2f}")

# 预测波动性分析
print(f"\n📊 预测波动性:")
print(f"   申购预测标准差: {pred_purchase.std():,.2f}")
print(f"   赎回预测标准差: {pred_redeem.std():,.2f}")
print(f"   净流入标准差: {net_flow.std():,.2f}")

# 与历史对比
print(f"\n🔍 与历史数据对比:")
purchase_change = (pred_purchase.mean() - ts_purchase_clean.mean()) / ts_purchase_clean.mean() * 100
redeem_change = (pred_redeem.mean() - ts_redeem_clean.mean()) / ts_redeem_clean.mean() * 100
print(f"   申购预测相对历史变化: {purchase_change:+.1f}%")
print(f"   赎回预测相对历史变化: {redeem_change:+.1f}%")

# 置信区间信息
print(f"\n🎯 预测置信度:")
print(f"   申购预测范围: {purchase_lower.mean():,.2f} - {purchase_upper.mean():,.2f}")
print(f"   赎回预测范围: {redeem_lower.mean():,.2f} - {redeem_upper.mean():,.2f}")

# 风险评估
purchase_risk = (purchase_upper - purchase_lower).mean() / pred_purchase.mean() * 100
redeem_risk = (redeem_upper - redeem_lower).mean() / pred_redeem.mean() * 100
print(f"\n⚠️  预测风险评估:")
print(f"   申购预测不确定性: ±{purchase_risk:.1f}%")
print(f"   赎回预测不确定性: ±{redeem_risk:.1f}%")

print("\n" + "="*60)
print("                   预测完成!")
print("="*60)
