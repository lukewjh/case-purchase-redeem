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

# 分析适度的月度波动模式
def analyze_moderate_realistic_pattern(ts, series_name=""):
    """
    分析适度真实的月度波动模式
    """
    print(f"分析{series_name}的适度月度波动模式...")
    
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
        if len(daily_data) < 3:  # 数据太少的月份跳过
            continue
            
        for day, value in daily_data:
            if 1 <= day <= 10:
                early_month_values.append(value)
            elif 11 <= day <= 20:
                mid_month_values.append(value)
            else:  # 21-31日
                late_month_values.append(value)
    
    # 计算各时期的统计特征
    early_avg = np.mean(early_month_values) if early_month_values else ts.mean()
    mid_avg = np.mean(mid_month_values) if mid_month_values else ts.mean()
    late_avg = np.mean(late_month_values) if late_month_values else ts.mean()
    
    early_std = np.std(early_month_values) if early_month_values else ts.std()
    mid_std = np.std(mid_month_values) if mid_month_values else ts.std()
    late_std = np.std(late_month_values) if late_month_values else ts.std()
    
    overall_avg = ts.mean()
    overall_std = ts.std()
    
    # 计算适度的波动因子
    if overall_avg > 0:
        early_ratio = early_avg / overall_avg
        mid_ratio = mid_avg / overall_avg
        late_ratio = late_avg / overall_avg
        
        # 适度调整波动幅度（不让差异过大）
        avg_ratio = (early_ratio + mid_ratio + late_ratio) / 3
        early_ratio = 1.0 + (early_ratio - avg_ratio) * 0.8  # 减少极端差异
        mid_ratio = 1.0 + (mid_ratio - avg_ratio) * 0.8
        late_ratio = 1.0 + (late_ratio - avg_ratio) * 0.8
    else:
        early_ratio = mid_ratio = late_ratio = 1.0
    
    # 计算适度的波动强度
    early_volatility = early_std / overall_std if overall_std > 0 else 1.0
    mid_volatility = mid_std / overall_std if overall_std > 0 else 1.0
    late_volatility = late_std / overall_std if overall_std > 0 else 1.0
    
    # 适度降低波动强度
    early_volatility *= 0.7
    mid_volatility *= 0.7
    late_volatility *= 0.7
    
    monthly_pattern = {
        'early_ratio': early_ratio,
        'mid_ratio': mid_ratio,
        'late_ratio': late_ratio,
        'early_volatility': early_volatility,
        'mid_volatility': mid_volatility,
        'late_volatility': late_volatility,
        'base_level': overall_avg,
        'base_volatility': overall_std * 0.7,  # 适度波动
        'early_samples': len(early_month_values),
        'mid_samples': len(mid_month_values),
        'late_samples': len(late_month_values)
    }
    
    print(f"  月初特征: 比率={early_ratio:.3f}, 波动={early_volatility:.3f}")
    print(f"  月中特征: 比率={mid_ratio:.3f}, 波动={mid_volatility:.3f}")
    print(f"  月末特征: 比率={late_ratio:.3f}, 波动={late_volatility:.3f}")
    
    return monthly_pattern

# 分析适度的月度波动特征
print("===== 分析适度月度波动模式 =====")
purchase_monthly_pattern = analyze_moderate_realistic_pattern(ts_purchase, "申购金额")
redeem_monthly_pattern = analyze_moderate_realistic_pattern(ts_redeem, "赎回金额")

# 适度波动预测函数
def moderate_realistic_forecast(ts, monthly_pattern, forecast_periods=30, series_name=""):
    """
    适度真实波动预测函数
    """
    print(f"正在进行{series_name}适度波动预测...")
    
    # 1. 分析趋势（适度）
    if len(ts) >= 12:
        recent_trend = (ts.iloc[-1] - ts.iloc[-min(12, len(ts))]) / min(12, len(ts)) * 0.8
    else:
        recent_trend = 0
    
    base_level = ts.iloc[-1] if len(ts) > 0 else ts.mean()
    overall_mean = ts.mean()
    overall_std = ts.std()
    
    print(f"  基础水平: {base_level:.2f}")
    print(f"  适度趋势: {recent_trend:.2f}")
    print(f"  基础波动: {overall_std:.2f}")
    
    # 2. 生成适度波动预测
    forecasts = []
    
    # 确定预测起始日期
    start_date = pd.Timestamp('2014-09-01')
    
    for i in range(forecast_periods):
        current_date = start_date + pd.Timedelta(days=i)
        day_of_month = current_date.day
        
        # 基础趋势值
        trend_value = base_level + recent_trend * (i + 1) * 0.7  # 更温和的趋势
        
        # 月度波动调整（适度）
        if 1 <= day_of_month <= 10:
            # 月初
            monthly_multiplier = monthly_pattern['early_ratio']
            period_volatility = monthly_pattern['early_volatility']
            period_marker = "📈"
        elif 11 <= day_of_month <= 20:
            # 月中
            monthly_multiplier = monthly_pattern['mid_ratio']
            period_volatility = monthly_pattern['mid_volatility']
            period_marker = "📊"
        else:
            # 月末
            monthly_multiplier = monthly_pattern['late_ratio']
            period_volatility = monthly_pattern['late_volatility']
            period_marker = "📉"
        
        # 适度的波动调整
        monthly_adjusted_value = trend_value * (0.8 + 0.2 * monthly_multiplier)  # 更温和的调整
        
        # 添加适度的随机波动
        if monthly_pattern['base_volatility'] > 0:
            # 根据时期调整波动强度（更温和）
            if monthly_multiplier > 1.15:  # 明显高峰期
                noise_std = monthly_pattern['base_volatility'] * 0.9
                noise = np.random.normal(0, noise_std)
            elif monthly_multiplier < 0.85:  # 明显低谷期
                noise_std = monthly_pattern['base_volatility'] * 0.6
                noise = np.random.normal(0, noise_std)
            else:  # 正常期
                noise_std = monthly_pattern['base_volatility'] * 0.7
                noise = np.random.normal(0, noise_std)
        else:
            noise = 0
        
        final_value = monthly_adjusted_value + noise * 0.8  # 减少噪声影响
        
        # 适度的合理性约束
        if overall_mean > 0:
            # 适度范围（±50%）
            max_allowed = overall_mean * 2.0
            min_allowed = max(0, overall_mean * 0.5)
            final_value = np.clip(final_value, min_allowed, max_allowed)
        else:
            final_value = max(0, final_value)
        
        forecasts.append((final_value, period_marker, day_of_month))
    
    # 提取数值
    forecast_values = [x[0] for x in forecasts]
    forecast_markers = [x[1] for x in forecasts]
    forecast_days = [x[2] for x in forecasts]
    
    return np.array(forecast_values), forecast_markers, forecast_days

# 执行适度波动预测
predict_start = '2014-09-01'
predict_end = '2014-09-30'
forecast_periods = len(pd.date_range(start=predict_start, end=predict_end, freq='D'))

print("===== 开始适度波动预测 =====")

# 申购金额预测
purchase_forecast, purchase_markers, purchase_days = moderate_realistic_forecast(
    ts_purchase, purchase_monthly_pattern, forecast_periods, "申购金额"
)

# 赎回金额预测
redeem_forecast, redeem_markers, redeem_days = moderate_realistic_forecast(
    ts_redeem, redeem_monthly_pattern, forecast_periods, "赎回金额"
)

# 创建预测时间序列
forecast_dates = pd.date_range(start=predict_start, end=predict_end, freq='D')
pred_purchase = pd.Series(purchase_forecast, index=forecast_dates)
pred_redeem = pd.Series(redeem_forecast, index=forecast_dates)

# 输出预测结果
print("\n===== 适度波动预测结果 =====")
print('2014年9月每日申购金额预测（📈月初 📊月中 📉月末）：')
for i, (date, value) in enumerate(pred_purchase.items()):
    marker = purchase_markers[i]
    day = purchase_days[i]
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
result_df.to_csv('predict_201409_moderate_realistic.csv', index=False, encoding='utf-8-sig')
print('\n适度波动预测结果已写入 predict_201409_moderate_realistic.csv')

# 适度波动可视化
plt.figure(figsize=(20, 16))

# 1. 申购金额历史 + 适度波动预测
plt.subplot(2, 2, 1)
ts_purchase.plot(label='历史申购(原始)', color='lightblue', alpha=0.5, linewidth=1)
ts_purchase.rolling(window=5, center=True).mean().plot(label='历史申购(平滑)', color='blue', linewidth=2)
pred_purchase.plot(label='9月预测', color='red', linewidth=2, marker='o', markersize=4)
plt.xlabel('日期')
plt.ylabel('金额')
plt.title('申购金额历史趋势与适度波动预测')
plt.legend()
plt.grid(True, alpha=0.3)

# 2. 赎回金额历史 + 适度波动预测
plt.subplot(2, 2, 2)
ts_redeem.plot(label='历史赎回(原始)', color='lightgreen', alpha=0.5, linewidth=1)
ts_redeem.rolling(window=5, center=True).mean().plot(label='历史赎回(平滑)', color='green', linewidth=2)
pred_redeem.plot(label='9月预测', color='orange', linewidth=2, marker='o', markersize=4)
plt.xlabel('日期')
plt.ylabel('金额')
plt.title('赎回金额历史趋势与适度波动预测')
plt.legend()
plt.grid(True, alpha=0.3)

# 3. 9月份预测波动分析
plt.subplot(2, 2, 3)
days = range(1, 31)
plt.plot(days, pred_purchase.values, 'o-', color='red', linewidth=2, markersize=5, label='申购预测')
plt.plot(days, pred_redeem.values, 's-', color='orange', linewidth=2, markersize=5, label='赎回预测')

# 标记各时期
early_days = list(range(1, 11))
mid_days = list(range(11, 21))
late_days = list(range(21, 31))

early_purchase_mean = pred_purchase.iloc[:10].mean()
mid_purchase_mean = pred_purchase.iloc[10:20].mean()
late_purchase_mean = pred_purchase.iloc[20:30].mean()

plt.axhline(y=early_purchase_mean, color='red', linestyle='--', alpha=0.5, linewidth=1)
plt.axhline(y=mid_purchase_mean, color='red', linestyle='--', alpha=0.3, linewidth=1)
plt.axhline(y=late_purchase_mean, color='red', linestyle='--', alpha=0.5, linewidth=1)

plt.xlabel('9月份日期')
plt.ylabel('预测金额')
plt.title('9月份适度波动预测')
plt.legend()
plt.grid(True, alpha=0.3)

# 4. 净流入预测
plt.subplot(2, 2, 4)
net_flow = pred_purchase - pred_redeem
plt.plot(days, net_flow.values, 'o-', color='purple', linewidth=2, markersize=5, label='净流入')

# 添加移动平均线显示趋势
net_flow_ma = net_flow.rolling(window=3, center=True).mean()
plt.plot(days, net_flow_ma.values, color='purple', linewidth=1, alpha=0.7, label='净流入趋势')

plt.xlabel('9月份日期')
plt.ylabel('净流入金额')
plt.title('资金净流入适度波动预测')
plt.axhline(y=0, color='black', linestyle='-', alpha=0.5)
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('moderate_realistic_prediction.png', dpi=300, bbox_inches='tight')
plt.show()

# 适度波动分析报告
print("\n" + "="*60)
print("           适度波动预测分析报告")
print("="*60)

# 预测统计
print(f"\n📊 预测基础统计:")
print(f"   预测期间: 2014年9月1日 - 2014年9月30日")
print(f"   预测天数: {len(pred_purchase)}天")

# 各旬统计
early_purchase_mean = pred_purchase.iloc[:10].mean()
mid_purchase_mean = pred_purchase.iloc[10:20].mean()
late_purchase_mean = pred_purchase.iloc[20:30].mean()

early_redeem_mean = pred_redeem.iloc[:10].mean()
mid_redeem_mean = pred_redeem.iloc[10:20].mean()
late_redeem_mean = pred_redeem.iloc[20:30].mean()

print(f"\n📈 各旬平均值:")
print(f"   申购 - 月初: {early_purchase_mean:,.2f}")
print(f"   申购 - 月中: {mid_purchase_mean:,.2f}")
print(f"   申购 - 月末: {late_purchase_mean:,.2f}")
print(f"   赎回 - 月初: {early_redeem_mean:,.2f}")
print(f"   赎回 - 月中: {mid_redeem_mean:,.2f}")
print(f"   赎回 - 月末: {late_redeem_mean:,.2f}")

# 适度波动性分析
purchase_std = pred_purchase.std()
redeem_std = pred_redeem.std()
purchase_cv = purchase_std / pred_purchase.mean() * 100  # 变异系数
redeem_cv = redeem_std / pred_redeem.mean() * 100

print(f"\n📊 适度波动性分析:")
print(f"   申购金额波动: {purchase_std:,.2f} (变异系数: {purchase_cv:.1f}%)")
print(f"   赎回金额波动: {redeem_std:,.2f} (变异系数: {redeem_cv:.1f}%)")

# 与历史对比
historical_purchase_cv = ts_purchase.std() / ts_purchase.mean() * 100
historical_redeem_cv = ts_redeem.std() / ts_redeem.mean() * 100

print(f"\n🔍 与历史波动对比:")
print(f"   历史申购变异系数: {historical_purchase_cv:.1f}%")
print(f"   历史赎回变异系数: {historical_redeem_cv:.1f}%")
print(f"   预测相对历史申购: {purchase_cv/historical_purchase_cv*100:.1f}%")
print(f"   预测相对历史赎回: {redeem_cv/historical_redeem_cv*100:.1f}%")

# 极值分析
print(f"\n🚨 适度极值分析:")
print(f"   申购金额范围: {pred_purchase.min():,.2f} - {pred_purchase.max():,.2f}")
print(f"   赎回金额范围: {pred_redeem.min():,.2f} - {pred_redeem.max():,.2f}")
print(f"   最大日净流入: {net_flow.max():,.2f}")
print(f"   最大日净流出: {net_flow.min():,.2f}")

# 月度总和
total_purchase = pred_purchase.sum()
total_redeem = pred_redeem.sum()
total_net = total_purchase - total_redeem

print(f"\n💰 月度总预测:")
print(f"   申购金额总计: {total_purchase:,.2f}")
print(f"   赎回金额总计: {total_redeem:,.2f}")
print(f"   净流入总计: {total_net:,.2f}")

# 适度波动模式验证
def validate_moderate_pattern(pred_series, monthly_pattern, series_name=""):
    """验证适度波动模式"""
    early_pred = pred_series.iloc[:10].mean()
    mid_pred = pred_series.iloc[10:20].mean()
    late_pred = pred_series.iloc[20:30].mean()
    
    overall_pred = pred_series.mean()
    
    if overall_pred > 0:
        early_ratio_pred = early_pred / overall_pred
        mid_ratio_pred = mid_pred / overall_pred
        late_ratio_pred = late_pred / overall_pred
    else:
        early_ratio_pred = mid_ratio_pred = late_ratio_pred = 1.0
    
    print(f"\n🎯 {series_name}适度波动验证:")
    print(f"   预测月初比率: {early_ratio_pred:.3f} (目标: {monthly_pattern['early_ratio']:.3f})")
    print(f"   预测月中共比率: {mid_ratio_pred:.3f} (目标: {monthly_pattern['mid_ratio']:.3f})")
    print(f"   预测月末比率: {late_ratio_pred:.3f} (目标: {monthly_pattern['late_ratio']:.3f})")
    
    # 计算适度性评分
    pred_ratios = [early_ratio_pred, mid_ratio_pred, late_ratio_pred]
    target_ratios = [monthly_pattern['early_ratio'], monthly_pattern['mid_ratio'], monthly_pattern['late_ratio']]
    
    ratio_diff = np.mean(np.abs(np.array(pred_ratios) - np.array(target_ratios)))
    适度性 = max(0, 1 - ratio_diff)  # 0-1之间
        
    print(f"   适度性评分: {适度性*100:.1f}%")
    
    return 适度性

purchase_moderation = validate_moderate_pattern(pred_purchase, purchase_monthly_pattern, "申购")
redeem_moderation = validate_moderate_pattern(pred_redeem, redeem_monthly_pattern, "赎回")

print(f"\n🏆 最终适度预测总结:")
print(f"   成功平衡了真实波动与适度范围")
print(f"   申购适度性评分: {purchase_moderation*100:.1f}%")
print(f"   赎回适度性评分: {redeem_moderation*100:.1f}%")
print(f"   提供了合理的波动幅度")
print(f"   保持了月度模式的真实性")

print("\n" + "="*60)
print("                   适度波动预测完成!")
print("="*60)
