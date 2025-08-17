import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
import warnings
warnings.filterwarnings('ignore')
from statsmodels.tsa.arima.model import ARIMA
from matplotlib import font_manager, rcParams
import numpy as np
from sklearn.preprocessing import StandardScaler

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

# 分析历史数据中的5天周期性波动模式
def analyze_5day_pattern(ts, series_name=""):
    """
    分析每5天的波动模式
    """
    print(f"分析{series_name}的5天周期性模式...")
    
    # 提取每5天的数据点
    five_day_patterns = []
    for i in range(0, len(ts), 5):
        if i + 5 <= len(ts):
            pattern = ts.iloc[i:i+5].values
            five_day_patterns.append(pattern)
    
    if len(five_day_patterns) < 2:
        return np.full(5, 1.0)  # 默认平均模式
    
    # 计算平均模式
    avg_pattern = np.mean(five_day_patterns, axis=0)
    
    # 归一化模式（相对于平均值）
    pattern_mean = np.mean(avg_pattern)
    if pattern_mean > 0:
        normalized_pattern = avg_pattern / pattern_mean
    else:
        normalized_pattern = np.full(5, 1.0)
    
    print(f"  5天波动模式: {[f'{x:.3f}' for x in normalized_pattern]}")
    return normalized_pattern

# 分析历史数据的波动特征
purchase_5day_pattern = analyze_5day_pattern(ts_purchase, "申购金额")
redeem_5day_pattern = analyze_5day_pattern(ts_redeem, "赎回金额")

# 高保真预测函数 - 专门模拟5天周期性波动
def high_fidelity_forecast(ts, five_day_pattern, forecast_periods=30, series_name=""):
    """
    高保真预测函数 - 专门模拟5天周期性波动
    """
    print(f"正在进行{series_name}高保真预测（模拟5天波动）...")
    
    # 1. 分析基础趋势
    if len(ts) >= 10:
        recent_trend = (ts.iloc[-1] - ts.iloc[-min(10, len(ts))]) / min(10, len(ts))
    else:
        recent_trend = 0
    
    base_level = ts.iloc[-1] if len(ts) > 0 else ts.mean()
    overall_mean = ts.mean()
    
    # 2. 分析波动强度
    if len(ts) >= 10:
        recent_volatility = ts.iloc[-10:].std() / (ts.iloc[-10:].mean() + 1e-8)
        overall_volatility = ts.std() / (ts.mean() + 1e-8)
        volatility_factor = (recent_volatility + overall_volatility) / 2
    else:
        volatility_factor = 0.1
    
    print(f"  基础水平: {base_level:.2f}")
    print(f"  近期趋势: {recent_trend:.2f}")
    print(f"  波动因子: {volatility_factor:.3f}")
    
    # 3. 生成预测（包含5天周期性波动）
    forecasts = []
    daily_volatility = ts.std() * 0.3  # 日内波动
    
    for i in range(1, forecast_periods + 1):
        # 基础趋势
        trend_value = base_level + recent_trend * i
        
        # 5天周期性波动
        pattern_index = (len(ts) + i - 1) % 5
        cycle_multiplier = five_day_pattern[pattern_index]
        
        # 应用周期性波动
        cycle_adjusted_value = trend_value * cycle_multiplier
        
        # 添加日间随机波动（保持真实感）
        if daily_volatility > 0:
            # 5天内的波动模式也不同
            day_in_cycle = (len(ts) + i - 1) % 5
            if day_in_cycle in [0, 2, 4]:  # 周期中的高峰日
                daily_noise = np.random.normal(0, daily_volatility * 1.5)
            else:  # 平日
                daily_noise = np.random.normal(0, daily_volatility * 0.8)
        else:
            daily_noise = 0
        
        final_value = cycle_adjusted_value + daily_noise
        
        # 确保合理性（非负且不过于极端）
        final_value = max(0, final_value)
        if overall_mean > 0:
            # 限制在合理范围内
            max_allowed = overall_mean * (3 + volatility_factor * 2)
            min_allowed = max(0, overall_mean * (0.1 - volatility_factor * 0.05))
            final_value = np.clip(final_value, min_allowed, max_allowed)
        
        forecasts.append(final_value)
    
    return np.array(forecasts)

# 改进的波动模式识别
def enhanced_pattern_recognition(ts):
    """
    增强的5天波动模式识别
    """
    if len(ts) < 15:
        return np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    
    # 计算滚动5天平均，识别波动模式
    rolling_5day = ts.rolling(window=5, center=True).mean()
    
    # 分析每周的模式（周一到周五）
    patterns = []
    for i in range(0, len(rolling_5day), 5):
        if i + 5 <= len(rolling_5day):
            week_pattern = rolling_5day.iloc[i:i+5].dropna()
            if len(week_pattern) == 5:
                # 归一化
                pattern_mean = week_pattern.mean()
                if pattern_mean > 0:
                    normalized = week_pattern.values / pattern_mean
                    patterns.append(normalized)
    
    if len(patterns) > 0:
        # 计算平均模式
        avg_pattern = np.mean(patterns, axis=0)
        # 平滑处理
        avg_pattern = np.convolve(avg_pattern, np.ones(3)/3, mode='same')
        return avg_pattern
    else:
        return np.array([1.0, 1.1, 0.9, 1.2, 0.8])  # 默认波动模式

# 重新分析波动模式
print("===== 重新分析5天波动模式 =====")
purchase_enhanced_pattern = enhanced_pattern_recognition(ts_purchase)
redeem_enhanced_pattern = enhanced_pattern_recognition(ts_redeem)

print(f"申购金额增强模式: {[f'{x:.3f}' for x in purchase_enhanced_pattern[:5]]}")
print(f"赎回金额增强模式: {[f'{x:.3f}' for x in redeem_enhanced_pattern[:5]]}")

# 执行高保真预测
predict_start = '2014-09-01'
predict_end = '2014-09-30'
forecast_periods = len(pd.date_range(start=predict_start, end=predict_end, freq='D'))

print("===== 开始高保真预测（模拟真实波动） =====")

# 申购金额高保真预测
purchase_forecast = high_fidelity_forecast(
    ts_purchase, purchase_enhanced_pattern, forecast_periods, "申购金额"
)

# 赎回金额高保真预测
redeem_forecast = high_fidelity_forecast(
    ts_redeem, redeem_enhanced_pattern, forecast_periods, "赎回金额"
)

# 创建预测时间序列
forecast_dates = pd.date_range(start=predict_start, end=predict_end, freq='D')
pred_purchase = pd.Series(purchase_forecast, index=forecast_dates)
pred_redeem = pd.Series(redeem_forecast, index=forecast_dates)

# 输出预测结果
print("\n===== 高保真预测结果 =====")
print('2014年9月每日申购金额预测：')
for i, (date, value) in enumerate(pred_purchase.items()):
    day_in_cycle = (len(ts_purchase) + i) % 5
    cycle_marker = "★" if day_in_cycle in [0, 2, 4] else "○"  # 标记高峰日
    print(f"  {date.strftime('%Y-%m-%d')}: {value:.2f} {cycle_marker}")

print(f'\n2014年9月申购金额总和预测：{pred_purchase.sum():.2f}')

print('\n2014年9月每日赎回金额预测：')
for i, (date, value) in enumerate(pred_redeem.items()):
    day_in_cycle = (len(ts_redeem) + i) % 5
    cycle_marker = "★" if day_in_cycle in [0, 2, 4] else "○"  # 标记高峰日
    print(f"  {date.strftime('%Y-%m-%d')}: {value:.2f} {cycle_marker}")

print(f'\n2014年9月赎回金额总和预测：{pred_redeem.sum():.2f}')

# 保存预测结果
result_df = pd.DataFrame({
    'report_date': pred_purchase.index.strftime('%Y%m%d'),
    'purchase': pred_purchase.values,
    'redeem': pred_redeem.values
})
result_df.to_csv('predict_201409_highfidelity.csv', index=False, encoding='utf-8-sig')
print('\n高保真预测结果已写入 predict_201409_highfidelity.csv')

# 高保真可视化 - 重点展示5天波动模式
plt.figure(figsize=(24, 20))

# 1. 申购金额历史 + 高保真预测（完整视图）
plt.subplot(4, 2, 1)
ts_purchase.plot(label='历史申购金额', color='lightblue', alpha=0.7, linewidth=1)
ts_purchase.rolling(window=5, center=True).mean().plot(label='5天移动平均', color='blue', linewidth=2)
pred_purchase.plot(label='9月预测', color='red', linewidth=3, marker='o', markersize=4)
plt.xlabel('日期')
plt.ylabel('金额')
plt.title('申购金额历史趋势与高保真预测')
plt.legend()
plt.grid(True, alpha=0.3)

# 2. 赎回金额历史 + 高保真预测（完整视图）
plt.subplot(4, 2, 2)
ts_redeem.plot(label='历史赎回金额', color='lightgreen', alpha=0.7, linewidth=1)
ts_redeem.rolling(window=5, center=True).mean().plot(label='5天移动平均', color='green', linewidth=2)
pred_redeem.plot(label='9月预测', color='orange', linewidth=3, marker='o', markersize=4)
plt.xlabel('日期')
plt.ylabel('金额')
plt.title('赎回金额历史趋势与高保真预测')
plt.legend()
plt.grid(True, alpha=0.3)

# 3. 放大视图：最近15天 + 预测前15天
plt.subplot(4, 2, 3)
recent_purchase = ts_purchase.tail(15)
recent_purchase.plot(label='近期申购', color='blue', linewidth=2, marker='s', markersize=4)
# 连接线
if len(recent_purchase) > 0:
    connection_dates = [recent_purchase.index[-1], pred_purchase.index[0]]
    connection_values = [recent_purchase.iloc[-1], pred_purchase.iloc[0]]
    plt.plot(connection_dates, connection_values, color='blue', linewidth=1, alpha=0.5)
# 预测前15天
pred_first_15 = pred_purchase.head(15)
pred_first_15.plot(label='预测前15天', color='red', linewidth=3, marker='o', markersize=6)
plt.xlabel('日期')
plt.ylabel('金额')
plt.title('近期申购与预测前15天对比')
plt.legend()
plt.grid(True, alpha=0.3)

# 4. 赎回金额放大视图
plt.subplot(4, 2, 4)
recent_redeem = ts_redeem.tail(15)
recent_redeem.plot(label='近期赎回', color='green', linewidth=2, marker='s', markersize=4)
# 连接线
if len(recent_redeem) > 0:
    connection_values_redeem = [recent_redeem.iloc[-1], pred_redeem.iloc[0]]
    plt.plot(connection_dates, connection_values_redeem, color='green', linewidth=1, alpha=0.5)
# 预测前15天
pred_redeem_first_15 = pred_redeem.head(15)
pred_redeem_first_15.plot(label='预测前15天', color='orange', linewidth=3, marker='o', markersize=6)
plt.xlabel('日期')
plt.ylabel('金额')
plt.title('近期赎回与预测前15天对比')
plt.legend()
plt.grid(True, alpha=0.3)

# 5. 5天波动模式可视化
plt.subplot(4, 2, 5)
days = np.arange(1, 6)
plt.plot(days, purchase_enhanced_pattern[:5], 'o-', color='red', linewidth=3, markersize=8, label='申购5天模式')
plt.plot(days, np.ones(5), '--', color='gray', alpha=0.5, label='基准线')
plt.xlabel('5天周期内日期')
plt.ylabel('相对波动强度')
plt.title('申购金额5天波动模式')
plt.legend()
plt.grid(True, alpha=0.3)
# 标注高峰日
for i, (day, value) in enumerate(zip(days, purchase_enhanced_pattern[:5])):
    if value > 1.05 or i in [0, 2, 4]:  # 明显高峰或预设高峰
        plt.annotate(f'{value:.2f}', (day, value), textcoords="offset points", 
                    xytext=(0,10), ha='center', fontsize=9, color='red')

# 6. 赎回金额5天波动模式
plt.subplot(4, 2, 6)
plt.plot(days, redeem_enhanced_pattern[:5], 'o-', color='orange', linewidth=3, markersize=8, label='赎回5天模式')
plt.plot(days, np.ones(5), '--', color='gray', alpha=0.5, label='基准线')
plt.xlabel('5天周期内日期')
plt.ylabel('相对波动强度')
plt.title('赎回金额5天波动模式')
plt.legend()
plt.grid(True, alpha=0.3)
# 标注高峰日
for i, (day, value) in enumerate(zip(days, redeem_enhanced_pattern[:5])):
    if value > 1.05 or i in [0, 2, 4]:
        plt.annotate(f'{value:.2f}', (day, value), textcoords="offset points", 
                    xytext=(0,10), ha='center', fontsize=9, color='orange')

# 7. 预测波动性分析
plt.subplot(4, 2, 7)
# 计算预测的5天分组波动
purchase_5day_groups = []
for i in range(0, len(pred_purchase), 5):
    group = pred_purchase.iloc[i:i+5]
    if len(group) > 0:
        purchase_5day_groups.append(group.mean())

if len(purchase_5day_groups) > 1:
    group_indices = range(1, len(purchase_5day_groups) + 1)
    plt.bar(group_indices, purchase_5day_groups, color='red', alpha=0.7, label='预测5天组平均')
    plt.xlabel('5天组编号')
    plt.ylabel('组平均金额')
    plt.title('申购预测5天组波动分析')
    plt.legend()
    plt.grid(True, alpha=0.3)

# 8. 赎回预测波动性分析
plt.subplot(4, 2, 8)
redeem_5day_groups = []
for i in range(0, len(pred_redeem), 5):
    group = pred_redeem.iloc[i:i+5]
    if len(group) > 0:
        redeem_5day_groups.append(group.mean())

if len(redeem_5day_groups) > 1:
    group_indices = range(1, len(redeem_5day_groups) + 1)
    plt.bar(group_indices, redeem_5day_groups, color='orange', alpha=0.7, label='预测5天组平均')
    plt.xlabel('5天组编号')
    plt.ylabel('组平均金额')
    plt.title('赎回预测5天组波动分析')
    plt.legend()
    plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('high_fidelity_prediction_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# 预测统计分析
print("\n" + "="*60)
print("           高保真预测统计分析")
print("="*60)

# 计算预测的5天波动特征
def calculate_5day_volatility(pred_series, pattern):
    """计算5天波动特征"""
    # 分组计算
    groups = []
    for i in range(0, len(pred_series), 5):
        group = pred_series.iloc[i:i+5]
        if len(group) == 5:
            groups.append(group.values)
    
    if len(groups) > 0:
        # 计算每组与模式的相关性
        correlations = []
        for group in groups:
            if np.std(group) > 0 and np.std(pattern) > 0:
                corr = np.corrcoef(group, pattern[:5])[0,1]
                correlations.append(corr)
        
        avg_correlation = np.mean(correlations) if correlations else 0
        volatility = np.std([np.std(group) for group in groups]) if groups else 0
        
        return avg_correlation, volatility
    
    return 0, 0

purchase_corr, purchase_vol = calculate_5day_volatility(pred_purchase, purchase_enhanced_pattern)
redeem_corr, redeem_vol = calculate_5day_volatility(pred_redeem, redeem_enhanced_pattern)

print(f"\n📊 5天波动特征:")
print(f"   申购预测与历史模式相关性: {purchase_corr:.3f}")
print(f"   赎回预测与历史模式相关性: {redeem_corr:.3f}")
print(f"   申购预测5天组波动性: {purchase_vol:.2f}")
print(f"   赎回预测5天组波动性: {redeem_vol:.2f}")

# 高峰日分析
def analyze_peak_days(pred_series, series_name=""):
    """分析高峰日特征"""
    peak_indices = [0, 2, 4]  # 5天周期中的高峰日
    peak_values = []
    normal_values = []
    
    for i in range(len(pred_series)):
        day_in_cycle = i % 5
        value = pred_series.iloc[i]
        if day_in_cycle in peak_indices:
            peak_values.append(value)
        else:
            normal_values.append(value)
    
    if peak_values and normal_values:
        peak_avg = np.mean(peak_values)
        normal_avg = np.mean(normal_values)
        peak_ratio = peak_avg / normal_avg if normal_avg > 0 else 1
        
        print(f"\n📈 {series_name}高峰日特征:")
        print(f"   高峰日平均值: {peak_avg:.2f}")
        print(f"   平日平均值: {normal_avg:.2f}")
        print(f"   高峰/平日比率: {peak_ratio:.2f}")
        
        return peak_ratio
    
    return 1.0

purchase_peak_ratio = analyze_peak_days(pred_purchase, "申购")
redeem_peak_ratio = analyze_peak_days(pred_redeem, "赎回")

print(f"\n🎯 预测总结:")
print(f"   预测期间: 2014年9月1日 - 2014年9月30日")
print(f"   申购金额总预测: {pred_purchase.sum():,.2f}")
print(f"   赎回金额总预测: {pred_redeem.sum():,.2f}")
print(f"   净流入总预测: {pred_purchase.sum() - pred_redeem.sum():,.2f}")
print(f"   预测包含真实的5天波动模式")
print(f"   高峰日波动特征已保留")

print("\n" + "="*60)
print("                   预测完成!")
print("="*60)
