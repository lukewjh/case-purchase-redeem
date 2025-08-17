import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox
from matplotlib import font_manager, rcParams
import numpy as np
import warnings
from itertools import product
from typing import Tuple, Optional, Union
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

warnings.filterwarnings('ignore')

# 设置中文显示
def setup_chinese_font():
    """设置中文字体显示"""
    try:
        font_path = "/System/Library/AssetsV2/com_apple_MobileAsset_Font7/3419f2a427639ad8c8e139149a287865a90fa17e.asset/AssetData/PingFang.ttc"
        rcParams['font.sans-serif'] = [font_manager.FontProperties(fname=font_path).get_name()]
        rcParams['axes.unicode_minus'] = False
        logger.info("中文字体设置成功")
    except Exception as e:
        logger.warning(f"中文字体设置失败: {e}")
        rcParams['font.sans-serif'] = ['SimHei']
        rcParams['axes.unicode_minus'] = False

# 数据加载和预处理类
class DataProcessor:
    """数据处理类"""
    
    @staticmethod
    def load_and_preprocess(file_path: str, start_date: str = '2014-03-01') -> pd.DataFrame:
        """
        加载并预处理数据
        
        Args:
            file_path: 数据文件路径
            start_date: 开始日期
            
        Returns:
            处理后的数据框
        """
        try:
            df = pd.read_csv(file_path, encoding='utf-8')
            df['report_date'] = pd.to_datetime(df['report_date'], format='%Y%m%d')
            trend = df.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum()
            trend = trend[trend.index >= start_date]
            logger.info(f"数据加载成功，共 {len(trend)} 条记录")
            return trend
        except Exception as e:
            logger.error(f"数据加载失败: {e}")
            raise

# 时间序列分析工具类
class TimeSeriesAnalyzer:
    """时间序列分析工具类"""
    
    @staticmethod
    def check_stationarity(ts: pd.Series, verbose: bool = True) -> Tuple[float, float, bool]:
        """
        检查时间序列平稳性
        
        Args:
            ts: 时间序列数据
            verbose: 是否打印详细信息
            
        Returns:
            (adf_statistic, p_value, is_stationary)
        """
        try:
            result = adfuller(ts.dropna())
            adf_statistic, p_value = result[0], result[1]
            is_stationary = p_value <= 0.05
            
            if verbose:
                logger.info(f'ADF统计量: {adf_statistic:.4f}')
                logger.info(f'p值: {p_value:.4f}')
                logger.info("序列是平稳的" if is_stationary else "序列不平稳")
            
            return adf_statistic, p_value, is_stationary
        except Exception as e:
            logger.error(f"平稳性检验失败: {e}")
            raise
    
    @staticmethod
    def auto_difference_order(ts: pd.Series, max_d: int = 2) -> int:
        """
        自动确定差分阶数
        
        Args:
            ts: 时间序列数据
            max_d: 最大差分阶数
            
        Returns:
            最优差分阶数
        """
        for d in range(max_d + 1):
            if d == 0:
                _, p_value, is_stationary = TimeSeriesAnalyzer.check_stationarity(ts, verbose=False)
                if is_stationary:
                    return d
            else:
                ts_diff = ts.diff().dropna()
                _, p_value, is_stationary = TimeSeriesAnalyzer.check_stationarity(ts_diff, verbose=False)
                if is_stationary:
                    return d
                ts = ts_diff
        return max_d

# SARIMA预测器类
class SARIMAPredictor:
    """SARIMA预测器类"""
    
    def __init__(self, seasonal_period: int = 7, max_params: Tuple[int, int, int, int] = (3, 3, 2, 2)):
        """
        初始化预测器
        
        Args:
            seasonal_period: 季节性周期
            max_params: (max_p, max_q, max_P, max_Q)
        """
        self.seasonal_period = seasonal_period
        self.max_p, self.max_q, self.max_P, self.max_Q = max_params
        self.best_models = {}
    
    def _search_best_parameters(self, ts: pd.Series, d: int) -> Tuple[Tuple, Tuple, float]:
        """
        搜索最优SARIMA参数
        
        Args:
            ts: 时间序列数据
            d: 差分阶数
            
        Returns:
            (best_order, best_seasonal_order, best_aic)
        """
        best_aic = np.inf
        best_order = None
        best_seasonal_order = None
        
        # 参数组合
        pdq = list(product(range(self.max_p + 1), [d], range(self.max_q + 1)))
        seasonal_pdq = [(x[0], 1, x[1], self.seasonal_period) 
                       for x in list(product(range(self.max_P + 1), range(self.max_Q + 1)))]
        
        total_combinations = len(pdq) * len(seasonal_pdq)
        logger.info(f"开始搜索最优参数，共 {total_combinations} 种组合...")
        
        processed = 0
        for param in pdq:
            for seasonal_param in seasonal_pdq:
                try:
                    model = ARIMA(ts, order=param, seasonal_order=seasonal_param)
                    fitted = model.fit()
                    if fitted.aic < best_aic:
                        best_aic = fitted.aic
                        best_order = param
                        best_seasonal_order = seasonal_param
                except Exception:
                    continue
                finally:
                    processed += 1
                    if processed % 100 == 0:
                        logger.info(f"已处理 {processed}/{total_combinations} 种组合")
        
        return best_order, best_seasonal_order, best_aic
    
    def fit_and_predict(self, ts: pd.Series, start_date: str, end_date: str, 
                       series_name: str = "series") -> Tuple[pd.Series, object]:
        """
        拟合模型并进行预测
        
        Args:
            ts: 时间序列数据
            start_date: 预测开始日期
            end_date: 预测结束日期
            series_name: 序列名称（用于日志）
            
        Returns:
            (预测结果, 拟合模型)
        """
        logger.info(f"开始处理 {series_name} 序列...")
        
        # 自动确定差分阶数
        d = TimeSeriesAnalyzer.auto_difference_order(ts)
        logger.info(f"自动选择差分阶数 d = {d}")
        
        # 搜索最优参数
        best_order, best_seasonal_order, best_aic = self._search_best_parameters(ts, d)
        logger.info(f'最优SARIMA参数: order={best_order}, seasonal_order={best_seasonal_order}, AIC={best_aic:.2f}')
        
        # 拟合最终模型
        final_model = ARIMA(ts, order=best_order, seasonal_order=best_seasonal_order)
        fitted_model = final_model.fit()
        
        # 残差白噪声检验
        try:
            lb_test = acorr_ljungbox(fitted_model.resid, lags=min(10, len(fitted_model.resid)//2), return_df=True)
            logger.info(f"{series_name} Ljung-Box 残差检验结果:")
            logger.info(f"\n{lb_test}")
        except Exception as e:
            logger.warning(f"{series_name} 残差检验失败: {e}")
        
        # 预测
        pred = fitted_model.predict(start=start_date, end=end_date, typ='levels')
        
        # 保存模型
        self.best_models[series_name] = fitted_model
        
        return pred, fitted_model

# 结果处理和可视化类
class ResultHandler:
    """结果处理和可视化类"""
    
    @staticmethod
    def save_predictions(pred_purchase: pd.Series, pred_redeem: pd.Series, 
                        filename: str = 'predict_201409_optimized.csv'):
        """
        保存预测结果
        
        Args:
            pred_purchase: 申购预测结果
            pred_redeem: 赎回预测结果
            filename: 保存文件名
        """
        try:
            result_df = pd.DataFrame({
                'report_date': pred_purchase.index.strftime('%Y%m%d'),
                'purchase': pred_purchase.values.astype(int),
                'redeem': pred_redeem.values.astype(int)
            })
            result_df.to_csv(filename, index=False, encoding='utf-8')
            logger.info(f'预测结果已写入 {filename}')
        except Exception as e:
            logger.error(f"保存预测结果失败: {e}")
            raise
    
    @staticmethod
    def plot_results(trend: pd.DataFrame, pred_purchase: pd.Series, pred_redeem: pd.Series):
        """
        绘制结果图
        
        Args:
            trend: 历史数据
            pred_purchase: 申购预测
            pred_redeem: 赎回预测
        """
        try:
            plt.figure(figsize=(14, 6))
            plt.plot(trend.index, trend['total_purchase_amt'], 
                    label='历史申购', color='blue', linewidth=1.5)
            plt.plot(pred_purchase.index, pred_purchase, 
                    label='2014年9月申购预测', linestyle='--', color='orange', linewidth=2)
            plt.plot(pred_redeem.index, pred_redeem, 
                    label='2014年9月赎回预测', linestyle=':', color='green', linewidth=2)
            plt.xlabel('日期')
            plt.ylabel('金额（分）')
            plt.title('申购与赎回金额历史与预测（优化版）')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()
            logger.info("结果可视化完成")
        except Exception as e:
            logger.error(f"绘图失败: {e}")

# 主程序类
class MainPredictor:
    """主预测程序类"""
    
    def __init__(self):
        setup_chinese_font()
        self.data_processor = DataProcessor()
        self.predictor = SARIMAPredictor()
        self.result_handler = ResultHandler()
    
    def run(self, file_path: str = 'user_balance_table.csv'):
        """
        运行完整的预测流程
        
        Args:
            file_path: 数据文件路径
        """
        try:
            # 1. 数据加载
            trend = self.data_processor.load_and_preprocess(file_path)
            
            # 2. 预测时间范围
            predict_start = '2014-09-01'
            predict_end = '2014-09-30'
            
            # 3. 分别预测申购和赎回
            pred_purchase, model_purchase = self.predictor.fit_and_predict(
                trend['total_purchase_amt'], predict_start, predict_end, "申购"
            )
            
            pred_redeem, model_redeem = self.predictor.fit_and_predict(
                trend['total_redeem_amt'], predict_start, predict_end, "赎回"
            )
            
            # 4. 输出预测结果
            self._print_results(pred_purchase, pred_redeem)
            
            # 5. 保存结果
            self.result_handler.save_predictions(pred_purchase, pred_redeem)
            
            # 6. 可视化
            self.result_handler.plot_results(trend, pred_purchase, pred_redeem)
            
            logger.info("预测流程完成")
            
        except Exception as e:
            logger.error(f"预测流程执行失败: {e}")
            raise
    
    def _print_results(self, pred_purchase: pd.Series, pred_redeem: pd.Series):
        """打印预测结果"""
        print('\n' + '='*50)
        print('2014年9月每日申购金额预测：')
        print('='*50)
        print(pred_purchase)
        print(f'申购总额预测：{pred_purchase.sum():,.2f}')
        
        print('\n' + '='*50)
        print('2014年9月每日赎回金额预测：')
        print('='*50)
        print(pred_redeem)
        print(f'赎回总额预测：{pred_redeem.sum():,.2f}')
        print('='*50)

# 程序入口
if __name__ == "__main__":
    # 创建预测器实例并运行
    predictor = MainPredictor()
    predictor.run('user_balance_table.csv')
