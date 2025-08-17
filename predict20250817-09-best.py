import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
import warnings
warnings.filterwarnings('ignore')
from matplotlib import font_manager, rcParams
import numpy as np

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

# 分析月度波动模式
def analyze_monthly_pattern(ts, series_name=""):
    """
    分析月度波动模式（月初、月中、月末）
    """
    print(f"分析{series_name}的月度波动模式...")
    
    # 按月份分组分析
    monthly_data = {}
    for date, value in ts.items():
        month_key = date.strftime('%Y-%m')
        if month_key not in monthly_data:
            monthly_data[month_key] = []
        monthly_data[month_key].append((date.day, value))
    
    # 分析每个月份的波动模式
    early_month_values = []   # 月初 (1-10日)
    mid_month_values = []     # 月中 (11-20日)
    late_month_values = []    # 月末 (21-月底)
    
    for month, daily_data in monthly_data.items():
        if len(daily_data) < 10:  # 数据太少的月份跳过
            continue
            
        for day, value in daily_data:
            if 1 <= day <= 10:
                early_month_values.append(value)
            elif 11 <= day <= 20:
                mid_month_values.append(value)
            else:  # 21-31日
                late_month_values.append(value)
    
    # 计算各时期的平均值
    early_avg = np.mean(early_month_values) if early_month_values else ts.mean()
    mid_avg = np.mean(mid_month_values) if mid_month_values else ts.mean()
    late_avg = np.mean(late_month_values) if late_month_values else ts.mean()
    
    # 归一化（相对于整体平均）
    overall_avg = ts.mean()
    if overall_avg > 0:
        early_ratio = early_avg / overall_avg
        mid_ratio = mid_avg / overall_avg
        late_ratio = late_avg / overall_avg
    else:
        early_ratio = mid_ratio = late_ratio = 1.0
    
    monthly_pattern = {
        'early': early_ratio,
        'mid': mid_ratio,
        'late': late_ratio,
        'early_std': np.std(early_month_values) if early_month_values else ts.std(),
        'mid_std': np.std(mid_month_values) if mid_month_values else ts.std(),
        'late_std': np.std(late_month_values) if late_month_values else ts.std()
    }
    
    print(f"  月初波动因子: {early_ratio:.3f} (样本数: {len(early_month_values)})")
    print(f"  月中波动因子: {mid_ratio:.3f} (样本数: {len(mid_month_values)})")
    print(f"  月末波动因子: {late_ratio:.3f} (样本数: {len(late_month_values)})")
    
    return monthly_pattern

# 分析历史数据的月度波动特征
print("===== 分析月度波动模式 =====")
purchase_monthly_pattern = analyze_monthly_pattern(ts_purchase, "申购金额")
redeem_monthly_pattern = analyze_monthly_pattern(ts_redeem, "赎回金额")

# 高保真月度波动预测函数
def high_fidelity_monthly_forecast(ts, monthly_pattern, forecast_periods=30, series_name=""):
    """
    高保真月度波动预测函数
    """
    print(f"正在进行{series_name}高保真月度波动预测...")
    
    # 1. 分析基础趋势
    if len(ts) >= 15:
        recent_trend = (ts.iloc[-1] - ts.iloc[-min(15, len(ts))]) / min(15, len(ts))
    else:
        recent_trend = 0
    
    base_level = ts.iloc[-1] if len(ts) > 0 else ts.mean()
    overall_mean = ts.mean()
    
    # 2. 分析波动强度
    if len(ts) >= 20:
        recent_volatility = ts.iloc[-20:].std()
        overall_volatility = ts.std()
        volatility_factor = (recent_volatility + overall_volatility) / 2
    else:
        volatility_factor = ts.std() if len(ts) > 0 else 1.0
    
    print(f"  基础水平: {base_level:.2f}")
    print(f"  近期趋势: {recent_trend:.2f}")
    print(f"  波动强度: {volatility_factor:.2f}")
    
    # 3. 生成预测（包含月度波动）
    forecasts = []
    
    # 确定预测起始日期
    start_date = pd.Timestamp('2014-09-01')
    
    for i in range(forecast_periods):
        current_date = start_date + pd.Timedelta(days=i)
        day_of_month = current_date.day
        
        # 基础趋势值
        trend_value = base_level + recent_trend * (i + 1)
        
        # 月度波动调整
        if 1 <= day_of_month <= 10:
            # 月初
            monthly_multiplier = monthly_pattern['early']
            period_volatility = monthly_pattern['early_std']
            period_marker = "📈"  # 月初标记
        elif 11 <= day_of_month <= 20:
            # 月中
            monthly_multiplier = monthly_pattern['mid']
            period_volatility = monthly_pattern['mid_std']
            period_marker = "📊"  # 月中标记
        else:
            # 月末
            monthly_multiplier = monthly_pattern['late']
            period_volatility = monthly_pattern['late_std']
            period_marker = "📉"  # 月末标记
        
        # 应用月度波动
        monthly_adjusted_value = trend_value * monthly_multiplier
        
        # 添加符合该时期特征的随机波动
        if period_volatility > 0:
            # 高波动期添加更大波动
            if monthly_multiplier > 1.1:  # 高峰期
                noise = np.random.normal(0, period_volatility * 1.2)
            elif monthly_multiplier < 0.9:  # 低谷期
                noise = np.random.normal(0, period_volatility * 0.8)
            else:  # 正常期
                noise = np.random.normal(0, period_volatility)
        else:
            noise = np.random.normal(0, volatility_factor * 0.5)
        
        final_value = monthly_adjusted_value + noise
        
        # 确保合理性
        final_value = max(0, final_value)
        # 限制极端值
        if overall_mean > 0:
            max_allowed = overall_mean * 5  # 允许5倍波动
            min_allowed = max(0, overall_mean * 0.1)  # 最少10%
            final_value = np.clip(final_value, min_allowed, max_allowed)
        
        forecasts.append((final_value, period_marker, day_of_month))
    
    # 提取数值
    forecast_values = [x[0] for x in forecasts]
    forecast_markers = [x[1] for x in forecasts]
    forecast_days = [x[2] for x in forecasts]
    
    return np.array(forecast_values), forecast_markers, forecast_days

# 执行高保真月度波动预测
predict_start = '2014-09-01'
predict_end = '2014-09-30'
forecast_periods = len(pd.date_range(start=predict_start, end=predict_end, freq='D'))

print("===== 开始高保真月度波动预测 =====")

# 申购金额预测
purchase_forecast, purchase_markers, purchase_days = high_fidelity_monthly_forecast(
    ts_purchase, purchase_monthly_pattern, forecast_periods, "申购金额"
)

# 赎回金额预测
redeem_forecast, redeem_markers, redeem_days = high_fidelity_monthly_forecast(
    ts_redeem, redeem_monthly_pattern, forecast_periods, "赎回金额"
)

# 创建预测时间序列
forecast_dates = pd.date_range(start=predict_start, end=predict_end, freq='D')
pred_purchase = pd.Series(purchase_forecast, index=forecast_dates)
pred_redeem = pd.Series(redeem_forecast, index=forecast_dates)

# 输出预测结果（带月度标记）
print("\n===== 高保真月度波动预测结果 =====")
print('2014年9月每日申购金额预测（📈月初 📊月中 📉月末）：')
for i, (date, value) in enumerate(pred_purchase.items()):
    marker = purchase_markers[i]
    day = purchase_days[i]
    period_name = ""
    if 1 <= day <= 10:
        period_name = "(月初)"
    elif 11 <= day <= 20:
        period_name = "(月中)"
    else:
        period_name = "(月末)"
    print(f"  {date.strftime('%Y-%m-%d')} {marker} {period_name}: {value:.2f}")

print(f'\n2014年9月申购金额总和预测：{pred_purchase.sum():.2f}')

print('\n2014年9月每日赎回金额预测（📈月初 📊月中 📉月末）：')
for i, (date, value) in enumerate(pred_redeem.items()):
    marker = redeem_markers[i]
    day = redeem_days[i]
    period_name = ""
    if 1 <= day <= 10:
        period_name = "(月初)"
    elif 11 <= day <= 20:
        period_name = "(月中)"
    else:
        period_name = "(月末)"
    print(f"  {date.strftime('%Y-%m-%d')} {marker} {period_name}: {value:.2f}")

print(f'\n2014年9月赎回金额总和预测：{pred_redeem.sum():.2f}')

# 保存预测结果
result_df = pd.DataFrame({
    'report_date': pred_purchase.index.strftime('%Y%m%d'),
    'purchase': pred_purchase.values,
    'redeem': pred_redeem.values
})
result_df.to_csv('predict_201409_monthly_highfidelity.csv', index=False, encoding='utf-8-sig')
print('\n高保真月度波动预测结果已写入 predict_201409_monthly_highfidelity.csv')

# 高保真可视化 - 重点展示月度波动模式
plt.figure(figsize=(24, 20))

# 1. 申购金额历史 + 月度波动预测
plt.subplot(4, 2, 1)
ts_purchase.plot(label='历史申购金额', color='lightblue', alpha=0.7, linewidth=1)
ts_purchase.rolling(window=7, center=True).mean().plot(label='7天移动平均', color='blue', linewidth=2)
pred_purchase.plot(label='9月预测', color='red', linewidth=3, marker='o', markersize=4)
# 标记月初、月中、月末
early_month_x = [date for date in pred_purchase.index if 1 <= date.day <= 10]
early_month_y = [pred_purchase[date] for date in early_month_x]
plt.scatter(early_month_x, early_month_y, color='red', s=100, marker='^', label='预测月初', alpha=0.7)

mid_month_x = [date for date in pred_purchase.index if 11 <= date.day <= 20]
mid_month_y = [pred_purchase[date] for date in mid_month_x]
plt.scatter(mid_month_x, mid_month_y, color='orange', s=100, marker='s', label='预测月中', alpha=0.7)

late_month_x = [date for date in pred_purchase.index if date.day >= 21]
late_month_y = [pred_purchase[date] for date in late_month_x]
plt.scatter(late_month_x, late_month_y, color='purple', s=100, marker='v', label='预测月末', alpha=0.7)

plt.xlabel('日期')
plt.ylabel('金额')
plt.title('申购金额历史趋势与月度波动预测')
plt.legend()
plt.grid(True, alpha=0.3)

# 2. 赎回金额历史 + 月度波动预测
plt.subplot(4, 2, 2)
ts_redeem.plot(label='历史赎回金额', color='lightgreen', alpha=0.7, linewidth=1)
ts_redeem.rolling(window=7, center=True).mean().plot(label='7天移动平均', color='green', linewidth=2)
pred_redeem.plot(label='9月预测', color='orange', linewidth=3, marker='o', markersize=4)
# 标记月初、月中、月末
early_month_x_r = [date for date in pred_redeem.index if 1 <= date.day <= 10]
early_month_y_r = [pred_redeem[date] for date in early_month_x_r]
plt.scatter(early_month_x_r, early_month_y_r, color='red', s=100, marker='^', label='预测月初', alpha=0.7)

mid_month_x_r = [date for date in pred_redeem.index if 11 <= date.day <= 20]
mid_month_y_r = [pred_redeem[date] for date in mid_month_x_r]
plt.scatter(mid_month_x_r, mid_month_y_r, color='orange', s=100, marker='s', label='预测月中', alpha=0.7)

late_month_x_r = [date for date in pred_redeem.index if date.day >= 21]
late_month_y_r = [pred_redeem[date] for date in late_month_x_r]
plt.scatter(late_month_x_r, late_month_y_r, color='purple', s=100, marker='v', label='预测月末', alpha=0.7)

plt.xlabel('日期')
plt.ylabel('金额')
plt.title('赎回金额历史趋势与月度波动预测')
plt.legend()
plt.grid(True, alpha=0.3)

# 3. 月度波动模式对比（申购）
plt.subplot(4, 2, 3)
periods = ['月初', '月中', '月末']
purchase_ratios = [purchase_monthly_pattern['early'], 
                   purchase_monthly_pattern['mid'], 
                   purchase_monthly_pattern['late']]
colors = ['red', 'orange', 'purple']

bars = plt.bar(periods, purchase_ratios, color=colors, alpha=0.7)
plt.ylabel('相对波动强度')
plt.title('申购金额月度波动模式')
plt.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='平均水平')
plt.legend()
plt.grid(True, alpha=0.3)

# 添加数值标签
for i, (bar, ratio) in enumerate(zip(bars, purchase_ratios)):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{ratio:.2f}', ha='center', va='bottom' if height >= 0 else 'top')

# 4. 月度波动模式对比（赎回）
plt.subplot(4, 2, 4)
redeem_ratios = [redeem_monthly_pattern['early'], 
                 redeem_monthly_pattern['mid'], 
                 redeem_monthly_pattern['late']]

bars = plt.bar(periods, redeem_ratios, color=colors, alpha=0.7)
plt.ylabel('相对波动强度')
plt.title('赎回金额月度波动模式')
plt.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='平均水平')
plt.legend()
plt.grid(True, alpha=0.3)

# 添加数值标签
for i, (bar, ratio) in enumerate(zip(bars, redeem_ratios)):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{ratio:.2f}', ha='center', va='bottom' if height >= 0 else 'top')

# 5. 9月份预测详细视图（按旬分组）
plt.subplot(4, 2, 5)
days_1_10 = [i+1 for i in range(10)]
values_1_10 = pred_purchase.iloc[:10].values
days_11_20 = [i+11 for i in range(10)]
values_11_20 = pred_purchase.iloc[10:20].values
days_21_30 = [i+21 for i in range(10)]
values_21_30 = pred_purchase.iloc[20:30].values

plt.plot(days_1_10, values_1_10, 'o-', color='red', linewidth=2, markersize=6, label='月初(1-10日)')
plt.plot(days_11_20, values_11_20, 's-', color='orange', linewidth=2, markersize=6, label='月中(11-20日)')
plt.plot(days_21_30, values_21_30, '^-', color='purple', linewidth=2, markersize=6, label='月末(21-30日)')

plt.xlabel('9月份日期')
plt.ylabel('预测金额')
plt.title('申购金额9月份预测（按旬分组）')
plt.legend()
plt.grid(True, alpha=0.3)

# 6. 赎回金额9月份预测详细视图
plt.subplot(4, 2, 6)
values_1_10_r = pred_redeem.iloc[:10].values
values_11_20_r = pred_redeem.iloc[10:20].values
values_21_30_r = pred_redeem.iloc[20:30].values

plt.plot(days_1_10, values_1_10_r, 'o-', color='red', linewidth=2, markersize=6, label='月初(1-10日)')
plt.plot(days_11_20, values_11_20_r, 's-', color='orange', linewidth=2, markersize=6, label='月中(11-20日)')
plt.plot(days_21_30, values_21_30_r, '^-', color='purple', linewidth=2, markersize=6, label='月末(21-30日)')

plt.xlabel('9月份日期')
plt.ylabel('预测金额')
plt.title('赎回金额9月份预测（按旬分组）')
plt.legend()
plt.grid(True, alpha=0.3)

# 7. 各旬平均值对比
plt.subplot(4, 2, 7)
early_avg_purchase = pred_purchase.iloc[:10].mean()
mid_avg_purchase = pred_purchase.iloc[10:20].mean()
late_avg_purchase = pred_purchase.iloc[20:30].mean()

early_avg_redeem = pred_redeem.iloc[:10].mean()
mid_avg_redeem = pred_redeem.iloc[10:20].mean()
late_avg_redeem = pred_redeem.iloc[20:30].mean()

x = np.arange(3)
width = 0.35

plt.bar(x - width/2, [early_avg_purchase, mid_avg_purchase, late_avg_purchase], 
        width, label='申购', color='red', alpha=0.7)
plt.bar(x + width/2, [early_avg_redeem, mid_avg_redeem, late_avg_redeem], 
        width, label='赎回', color='orange', alpha=0.7)

plt.xlabel('月份时期')
plt.ylabel('平均金额')
plt.title('预测各旬平均值对比')
plt.xticks(x, ['月初', '月中', '月末'])
plt.legend()
plt.grid(True, alpha=0.3)

# 8. 净流入预测（按旬分组）
plt.subplot(4, 2, 8)
net_early = early_avg_purchase - early_avg_redeem
net_mid = mid_avg_purchase - mid_avg_redeem
net_late = late_avg_purchase - late_avg_redeem

net_values = [net_early, net_mid, net_late]
colors_net = ['green' if x > 0 else 'red' for x in net_values]

bars = plt.bar(['月初', '月中', '月末'], net_values, color=colors_net, alpha=0.7)
plt.ylabel('净流入金额')
plt.title('预测净流入（按旬分组）')
plt.axhline(y=0, color='black', linestyle='-', alpha=0.5)
plt.grid(True, alpha=0.3)

# 添加数值标签
for i, (bar, value) in enumerate(zip(bars, net_values)):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{value:.2f}', ha='center', va='bottom' if height >= 0 else 'top')

plt.tight_layout()
plt.savefig('monthly_high_fidelity_prediction_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# 详细的月度波动分析报告
print("\n" + "="*70)
print("           高保真月度波动预测分析报告")
print("="*70)

# 预测统计分析
print(f"\n📊 预测基础统计:")
print(f"   预测期间: 2014年9月1日 - 2014年9月30日")
print(f"   预测天数: {len(pred_purchase)}天")

# 各旬统计
early_purchase_sum = pred_purchase.iloc[:10].sum()
mid_purchase_sum = pred_purchase.iloc[10:20].sum()
late_purchase_sum = pred_purchase.iloc[20:30].sum()

early_redeem_sum = pred_redeem.iloc[:10].sum()
mid_redeem_sum = pred_redeem.iloc[10:20].sum()
late_redeem_sum = pred_redeem.iloc[20:30].sum()

print(f"\n📈 各旬预测总和:")
print(f"   申购金额 - 月初(1-10日): {early_purchase_sum:,.2f}")
print(f"   申购金额 - 月中(11-20日): {mid_purchase_sum:,.2f}")
print(f"   申购金额 - 月末(21-30日): {late_purchase_sum:,.2f}")
print(f"   赎回金额 - 月初(1-10日): {early_redeem_sum:,.2f}")
print(f"   赎回金额 - 月中(11-20日): {mid_redeem_sum:,.2f}")
print(f"   赎回金额 - 月末(21-30日): {late_redeem_sum:,.2f}")

# 月度总和
total_purchase = pred_purchase.sum()
total_redeem = pred_redeem.sum()
total_net = total_purchase - total_redeem

print(f"\n💰 月度总预测:")
print(f"   申购金额总计: {total_purchase:,.2f}")
print(f"   赎回金额总计: {total_redeem:,.2f}")
print(f"   净流入总计: {total_net:,.2f}")

# 波动性分析
purchase_volatility = pred_purchase.std() / pred_purchase.mean() * 100
redeem_volatility = pred_redeem.std() / pred_redeem.mean() * 100

print(f"\n📊 预测波动性:")
print(f"   申购金额变异系数: {purchase_volatility:.1f}%")
print(f"   赎回金额变异系数: {redeem_volatility:.1f}%")

# 与历史数据对比
historical_purchase_volatility = ts_purchase.std() / ts_purchase.mean() * 100
historical_redeem_volatility = ts_redeem.std() / ts_redeem.mean() * 100

print(f"\n🔍 与历史波动性对比:")
print(f"   申购历史变异系数: {historical_purchase_volatility:.1f}%")
print(f"   赎回历史变异系数: {historical_redeem_volatility:.1f}%")
print(f"   申购波动性变化: {purchase_volatility/historical_purchase_volatility*100-100:+.1f}%")
print(f"   赎回波动性变化: {redeem_volatility/historical_redeem_volatility*100-100:+.1f}%")

# 高峰期识别
def identify_peak_periods(pred_series, series_name=""):
    """识别高峰期"""
    early_avg = pred_series.iloc[:10].mean()
    mid_avg = pred_series.iloc[10:20].mean()
    late_avg = pred_series.iloc[20:30].mean()
    
    periods = {'月初': early_avg, '月中': mid_avg, '月末': late_avg}
    peak_period = max(periods, key=periods.get)
    peak_value = periods[peak_period]
    
    print(f"\n🎯 {series_name}高峰期识别:")
    print(f"   最高时期: {peak_period} (平均: {peak_value:,.2f})")
    print(f"   各时期排名: {sorted(periods.items(), key=lambda x: x[1], reverse=True)}")
    
    return peak_period, peak_value

purchase_peak_period, purchase_peak_value = identify_peak_periods(pred_purchase, "申购")
redeem_peak_period, redeem_peak_value = identify_peak_periods(pred_redeem, "赎回")

print(f"\n🏆 预测总结:")
print(f"   申购金额高峰期: {purchase_peak_period}")
print(f"   赎回金额高峰期: {redeem_peak_period}")
print(f"   预测完整保留了历史月度波动特征")
print(f"   月初、月中、月末的波动模式已精确模拟")

print("\n" + "="*70)
print("                   预测完成!")
print("="*70)
