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
from statsmodels.stats.diagnostic import acorr_ljungbox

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

# 读取CSV文件，指定UTF-8编码
file_path = 'user_balance_table.csv'
df = pd.read_csv(file_path, encoding='utf-8')

# 数据预处理
print("===== 数据预处理 =====")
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
ts_redeem = trend['total_redeem_amt']

print(f"数据时间范围: {ts.index.min()} 到 {ts.index.max()}")
print(f"申购金额数据点数: {len(ts)}")
print(f"赎回金额数据点数: {len(ts_redeem)}")

# ADF检验函数
def perform_adf_test(series, name):
    print(f'===== ADF检验：{name} =====')
    try:
        adf_result = adfuller(series.dropna())
        print(f'ADF统计量: {adf_result[0]:.4f}')
        print(f'p值: {adf_result[1]:.4f}')
        print('临界值:')
        for key, value in adf_result[4].items():
            print(f'\t{key}: {value:.4f}')
        
        if adf_result[1] <= 0.05:
            print("结论: 序列是平稳的")
            return True
        else:
            print("结论: 序列是非平稳的")
            return False
    except Exception as e:
        print(f"ADF检验出错: {e}")
        return False
    print()

# 对申购金额和赎回金额做ADF检验
print("===== 平稳性检验 =====")
is_stationary_purchase = perform_adf_test(ts, "申购金额原序列")
is_stationary_purchase_diff = perform_adf_test(ts.diff().dropna(), "申购金额一阶差分")
is_stationary_redeem = perform_adf_test(ts_redeem, "赎回金额原序列")
is_stationary_redeem_diff = perform_adf_test(ts_redeem.diff().dropna(), "赎回金额一阶差分")

# 优化的网格搜索函数 - 增强版
def find_best_arima_params_enhanced(ts, max_p=5, max_d=2, max_q=5, seasonal=False, m=1):
    """
    增强版ARIMA参数搜索
    """
    best_aic = np.inf
    best_order = None
    best_model = None
    results = []
    
    print(f"正在搜索最优参数...")
    total_combinations = (max_p + 1) * (max_d + 1) * (max_q + 1)
    processed = 0
    
    for p in range(0, max_p + 1):
        for d in range(0, max_d + 1):
            for q in range(0, max_q + 1):
                if p == 0 and d == 0 and q == 0:
                    continue
                processed += 1
                if processed % 20 == 0:
                    print(f"进度: {processed}/{total_combinations}")
                
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        if seasonal:
                            from statsmodels.tsa.arima.model import ARIMA
                            model = ARIMA(ts, order=(p, d, q), seasonal_order=(0, 0, 0, m))
                        else:
                            model = ARIMA(ts, order=(p, d, q))
                        fitted_model = model.fit()
                        
                        # 检查模型是否合理
                        if not np.isnan(fitted_model.aic) and not np.isinf(fitted_model.aic):
                            results.append({
                                'order': (p, d, q),
                                'aic': fitted_model.aic,
                                'bic': fitted_model.bic
                            })
                            
                            if fitted_model.aic < best_aic:
                                best_aic = fitted_model.aic
                                best_order = (p, d, q)
                                best_model = fitted_model
                except Exception as e:
                    continue
    
    # 按AIC排序显示前5个结果
    if results:
        results_sorted = sorted(results, key=lambda x: x['aic'])
        print(f"\n前5个最优参数组合:")
        for i, result in enumerate(results_sorted[:5]):
            print(f"{i+1}. ARIMA{result['order']} - AIC: {result['aic']:.2f}, BIC: {result['bic']:.2f}")
    
    return best_order, best_aic, best_model

# 自动确定最优参数
print("===== 寻找最优ARIMA参数 =====")
print("申购金额模型参数选择中...")
best_order_purchase, best_aic_purchase, best_model_purchase = find_best_arima_params_enhanced(ts, max_p=5, max_d=2, max_q=5)

print("赎回金额模型参数选择中...")
best_order_redeem, best_aic_redeem, best_model_redeem = find_best_arima_params_enhanced(ts_redeem, max_p=5, max_d=2, max_q=5)

print(f'\n申购金额最优ARIMA参数: {best_order_purchase}, AIC: {best_aic_purchase:.2f}')
print(f'赎回金额最优ARIMA参数: {best_order_redeem}, AIC: {best_aic_redeem:.2f}')

# 尝试季节性模型（如果数据量足够）
if len(ts) > 60:  # 如果有足够数据点
    print("\n===== 尝试季节性模型 =====")
    try:
        print("申购金额季节性模型参数选择中...")
        seasonal_order_purchase, seasonal_aic_purchase, seasonal_model_purchase = find_best_arima_params_enhanced(
            ts, max_p=3, max_d=1, max_q=3, seasonal=True, m=7)
        
        if seasonal_aic_purchase < best_aic_purchase:
            print(f"季节性模型更优! ARIMA{seasonal_order_purchase} - AIC: {seasonal_aic_purchase:.2f}")
            best_order_purchase = seasonal_order_purchase
            best_model_purchase = seasonal_model_purchase
            best_aic_purchase = seasonal_aic_purchase
    except Exception as e:
        print(f"季节性模型构建失败: {e}")

# 使用最优参数重新建模
print("===== 模型拟合 =====")
try:
    model_purchase = ARIMA(ts, order=best_order_purchase)
    model_fit_purchase = model_purchase.fit()
    print("申购金额模型拟合完成")
except Exception as e:
    print(f"申购金额模型拟合失败，使用默认参数: {e}")
    # 使用简单参数作为备选
    model_purchase = ARIMA(ts, order=(1, 1, 1))
    model_fit_purchase = model_purchase.fit()

try:
    model_redeem = ARIMA(ts_redeem, order=best_order_redeem)
    model_fit_redeem = model_redeem.fit()
    print("赎回金额模型拟合完成")
except Exception as e:
    print(f"赎回金额模型拟合失败，使用默认参数: {e}")
    model_redeem = ARIMA(ts_redeem, order=(1, 1, 1))
    model_fit_redeem = model_redeem.fit()

# 模型诊断
print("===== 模型诊断 =====")
try:
    print("申购金额模型摘要:")
    print(model_fit_purchase.summary())
except:
    print("无法显示申购金额模型摘要")

try:
    print("\n赎回金额模型摘要:")
    print(model_fit_redeem.summary())
except:
    print("无法显示赎回金额模型摘要")

# 残差分析
print("===== 残差分析 =====")
try:
    residuals_purchase = model_fit_purchase.resid
    residuals_redeem = model_fit_redeem.resid
    
    # Ljung-Box检验
    try:
        ljung_box_purchase = acorr_ljungbox(residuals_purchase, lags=10, return_df=True)
        ljung_box_redeem = acorr_ljungbox(residuals_redeem, lags=10, return_df=True)
        
        print("申购金额残差Ljung-Box检验:")
        print(ljung_box_purchase)
        
        print("赎回金额残差Ljung-Box检验:")
        print(ljung_box_redeem)
    except Exception as e:
        print(f"残差检验出错: {e}")
        
except Exception as e:
    print(f"残差分析出错: {e}")

# 改进的回测验证
def enhanced_backtest(ts, order, test_size=30, step_size=1):
    """
    增强版回测函数
    """
    if len(ts) <= test_size:
        test_size = len(ts) // 3
    
    train = ts[:-test_size]
    test = ts[-test_size:]
    predictions = []
    actuals = []
    
    for i in range(0, len(test), step_size):
        try:
            current_train = pd.concat([train, test[:i]]) if i > 0 else train
            model = ARIMA(current_train, order=order)
            fitted = model.fit()
            pred = fitted.forecast(steps=min(step_size, len(test) - i))
            
            if isinstance(pred, (pd.Series, pd.DataFrame)):
                predictions.extend(pred.values[:step_size])
            else:
                predictions.extend(pred[:step_size])
                
            actual_chunk = test.iloc[i:i+step_size]
            actuals.extend(actual_chunk.values)
        except Exception as e:
            # 如果出错，使用简单预测
            last_value = current_train.iloc[-1] if len(current_train) > 0 else 0
            predictions.extend([last_value] * min(step_size, len(test) - i))
            actual_chunk = test.iloc[i:i+step_size]
            actuals.extend(actual_chunk.values)
    
    mae = np.mean(np.abs(np.array(predictions) - np.array(actuals)))
    rmse = np.sqrt(np.mean((np.array(predictions) - np.array(actuals)) ** 2))
    
    return mae, rmse, predictions, actuals

print("===== 回测验证 =====")
test_size = min(30, len(ts) // 6)  # 使用约16%的数据作为测试集
print(f"使用最后{test_size}个数据点进行回测")

try:
    mae_purchase, rmse_purchase, preds_purchase, actuals_purchase = enhanced_backtest(
        ts, best_order_purchase, test_size)
    print(f'申购金额回测 - MAE: {mae_purchase:.2f}, RMSE: {rmse_purchase:.2f}')
except Exception as e:
    print(f"申购金额回测失败: {e}")
    mae_purchase, rmse_purchase = 0, 0

try:
    mae_redeem, rmse_redeem, preds_redeem, actuals_redeem = enhanced_backtest(
        ts_redeem, best_order_redeem, test_size)
    print(f'赎回金额回测 - MAE: {mae_redeem:.2f}, RMSE: {rmse_redeem:.2f}')
except Exception as e:
    print(f"赎回金额回测失败: {e}")
    mae_redeem, rmse_redeem = 0, 0

# 预测2014年9月
print("===== 2014年9月预测 =====")
predict_start = '2014-09-01'
predict_end = '2014-09-30'

try:
    pred_purchase = model_fit_purchase.predict(start=predict_start, end=predict_end, typ='levels')
    print('2014年9月每日申购金额预测：')
    print(pred_purchase)
    print(f'2014年9月申购金额总和预测：{pred_purchase.sum():.2f}')
except Exception as e:
    print(f"申购金额预测失败: {e}")
    # 使用简单方法预测
    last_value = ts.iloc[-1]
    pred_purchase = pd.Series([last_value] * 30, 
                             index=pd.date_range(start=predict_start, end=predict_end, freq='D'))
    print("使用最后值作为预测")

try:
    pred_redeem = model_fit_redeem.predict(start=predict_start, end=predict_end, typ='levels')
    print('2014年9月每日赎回金额预测：')
    print(pred_redeem)
    print(f'2014年9月赎回金额总和预测：{pred_redeem.sum():.2f}')
except Exception as e:
    print(f"赎回金额预测失败: {e}")
    # 使用简单方法预测
    last_value = ts_redeem.iloc[-1]
    pred_redeem = pd.Series([last_value] * 30, 
                           index=pd.date_range(start=predict_start, end=predict_end, freq='D'))
    print("使用最后值作为预测")

# 合并预测结果，写入csv
try:
    result_df = pd.DataFrame({
        'report_date': pred_purchase.index.strftime('%Y%m%d'),
        'purchase': pred_purchase.values,
        'redeem': pred_redeem.values
    })
    result_df.to_csv('predict_201409.csv', index=False, encoding='utf-8-sig')
    print('预测结果已写入 predict_201409.csv')
except Exception as e:
    print(f"保存预测结果失败: {e}")

# 可视化预测结果
try:
    plt.figure(figsize=(20, 15))

    # 申购金额预测图
    plt.subplot(3, 2, 1)
    ts.plot(label='历史申购金额', color='blue', alpha=0.7)
    pred_purchase.plot(label='2014年9月申购预测', style='--', color='red', linewidth=2)
    plt.xlabel('报告日期')
    plt.ylabel('金额')
    plt.title('申购金额历史与2014年9月预测')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 赎回金额预测图
    plt.subplot(3, 2, 2)
    ts_redeem.plot(label='历史赎回金额', color='green', alpha=0.7)
    pred_redeem.plot(label='2014年9月赎回预测', style='--', color='orange', linewidth=2)
    plt.xlabel('报告日期')
    plt.ylabel('金额')
    plt.title('赎回金额历史与2014年9月预测')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 申购金额残差图
    plt.subplot(3, 2, 3)
    try:
        plt.plot(residuals_purchase, color='blue', alpha=0.7)
        plt.title('申购金额模型残差')
        plt.xlabel('时间')
        plt.ylabel('残差')
        plt.grid(True, alpha=0.3)
    except:
        plt.text(0.5, 0.5, '残差图生成失败', ha='center', va='center')
        plt.title('申购金额模型残差')

    # 赎回金额残差图
    plt.subplot(3, 2, 4)
    try:
        plt.plot(residuals_redeem, color='green', alpha=0.7)
        plt.title('赎回金额模型残差')
        plt.xlabel('时间')
        plt.ylabel('残差')
        plt.grid(True, alpha=0.3)
    except:
        plt.text(0.5, 0.5, '残差图生成失败', ha='center', va='center')
        plt.title('赎回金额模型残差')

    # 回测结果对比图
    plt.subplot(3, 2, 5)
    try:
        if 'actuals_purchase' in locals():
            plt.plot(actuals_purchase, label='实际值', color='blue', alpha=0.7)
            plt.plot(preds_purchase, label='预测值', color='red', alpha=0.7, linestyle='--')
            plt.title(f'申购金额回测结果 (MAE: {mae_purchase:.2f})')
            plt.legend()
            plt.grid(True, alpha=0.3)
    except:
        plt.text(0.5, 0.5, '回测图生成失败', ha='center', va='center')
        plt.title('申购金额回测结果')

    # 赎回金额回测结果对比图
    plt.subplot(3, 2, 6)
    try:
        if 'actuals_redeem' in locals():
            plt.plot(actuals_redeem, label='实际值', color='green', alpha=0.7)
            plt.plot(preds_redeem, label='预测值', color='orange', alpha=0.7, linestyle='--')
            plt.title(f'赎回金额回测结果 (MAE: {mae_redeem:.2f})')
            plt.legend()
            plt.grid(True, alpha=0.3)
    except:
        plt.text(0.5, 0.5, '回测图生成失败', ha='center', va='center')
        plt.title('赎回金额回测结果')

    plt.tight_layout()
    plt.savefig('prediction_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
except Exception as e:
    print(f"可视化失败: {e}")

# 显示模型信息
print("===== 最终模型信息 =====")
try:
    print(f"申购金额模型: ARIMA{best_order_purchase}")
    print(f"赎回金额模型: ARIMA{best_order_redeem}")
    print(f"AIC(申购): {model_fit_purchase.aic:.2f}")
    print(f"AIC(赎回): {model_fit_redeem.aic:.2f}")
    print(f"BIC(申购): {model_fit_purchase.bic:.2f}")
    print(f"BIC(赎回): {model_fit_redeem.bic:.2f}")
except:
    print("无法显示模型信息")

print("\n===== 预测总结 =====")
try:
    print(f"2014年9月申购金额预测总和: {pred_purchase.sum():.2f}")
    print(f"2014年9月赎回金额预测总和: {pred_redeem.sum():.2f}")
    print(f"净流入预测: {pred_purchase.sum() - pred_redeem.sum():.2f}")
except:
    print("预测总结生成失败")
