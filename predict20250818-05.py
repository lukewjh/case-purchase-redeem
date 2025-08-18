import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import holidays
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import warnings
warnings.filterwarnings('ignore')

# 定义中国节假日
cn_holidays = holidays.CountryHoliday('CN')

# 1. 数据加载与预处理
def load_data():
    # 加载用户基本信息
    user_profile = pd.read_csv('user_profile_table.csv')
    
    # 加载用户余额宝交易数据
    user_balance = pd.read_csv('user_balance_table.csv')
    user_balance['report_date'] = pd.to_datetime(user_balance['report_date'], format='%Y%m%d')
    
    # 加载收益率数据
    mfd_interest = pd.read_csv('mfd_day_share_interest.csv')
    mfd_interest['mfd_date'] = pd.to_datetime(mfd_interest['mfd_date'], format='%Y%m%d')
    
    # 加载Shibor利率数据
    shibor = pd.read_csv('mfd_bank_shibor.csv')
    shibor['mfd_date'] = pd.to_datetime(shibor['mfd_date'], format='%Y%m%d')
    
    return user_profile, user_balance, mfd_interest, shibor

# 2. 特征工程
def feature_engineering(user_balance, mfd_interest, shibor):
    # 按日期聚合用户交易数据
    daily_agg = user_balance.groupby('report_date').agg({
        'total_purchase_amt': 'sum',
        'total_redeem_amt': 'sum',
        'user_id': 'nunique',
        'tBalance': 'mean',
        'yBalance': 'mean',
        'direct_purchase_amt': 'sum',
        'purchase_bal_amt': 'sum',
        'purchase_bank_amt': 'sum',
        'consume_amt': 'sum',
        'transfer_amt': 'sum',
        'tftobal_amt': 'sum',
        'tftocard_amt': 'sum',
        'share_amt': 'sum'
    }).reset_index()
    
    # 合并收益率数据
    daily_data = pd.merge(daily_agg, mfd_interest, left_on='report_date', right_on='mfd_date', how='left')
    
    # 合并Shibor利率数据
    daily_data = pd.merge(daily_data, shibor, left_on='report_date', right_on='mfd_date', how='left')
    
    # 删除重复的日期列
    daily_data.drop(['mfd_date_x', 'mfd_date_y'], axis=1, inplace=True)
    
    # 添加时间特征
    daily_data['day_of_week'] = daily_data['report_date'].dt.dayofweek
    daily_data['day_of_month'] = daily_data['report_date'].dt.day
    daily_data['month'] = daily_data['report_date'].dt.month
    daily_data['is_weekend'] = (daily_data['day_of_week'] >= 5).astype(int)
    
    # 添加中国节假日特征
    daily_data['is_holiday'] = daily_data['report_date'].apply(lambda x: x in cn_holidays).astype(int)
    
    # 添加收益率变化特征
    daily_data['yield_change'] = daily_data['mfd_daily_yield'].diff()
    daily_data['yield_change_7d'] = daily_data['mfd_daily_yield'].diff(7)
    
    # 添加滞后特征
    for lag in [1, 2, 3, 7, 14, 30]:
        daily_data[f'purchase_lag_{lag}'] = daily_data['total_purchase_amt'].shift(lag)
        daily_data[f'redeem_lag_{lag}'] = daily_data['total_redeem_amt'].shift(lag)
        daily_data[f'yield_lag_{lag}'] = daily_data['mfd_daily_yield'].shift(lag)
    
    # 添加移动平均特征
    for window in [7, 14, 30]:
        daily_data[f'purchase_ma_{window}'] = daily_data['total_purchase_amt'].rolling(window=window).mean()
        daily_data[f'redeem_ma_{window}'] = daily_data['total_redeem_amt'].rolling(window=window).mean()
        daily_data[f'yield_ma_{window}'] = daily_data['mfd_daily_yield'].rolling(window=window).mean()
    
    # 填充缺失值
    daily_data.fillna(method='ffill', inplace=True)
    daily_data.fillna(method='bfill', inplace=True)
    
    return daily_data

# 3. 数据分割
def split_data(daily_data, test_size=0.2):
    # 按时间排序
    daily_data = daily_data.sort_values('report_date')
    
    # 分割训练集和测试集
    train_size = int(len(daily_data) * (1 - test_size))
    train = daily_data.iloc[:train_size]
    test = daily_data.iloc[train_size:]
    
    return train, test

# 4. 模型训练
def train_models(train, target_col):
    # 特征选择
    features = [
        'day_of_week', 'day_of_month', 'month', 'is_weekend', 'is_holiday',
        'yield_change', 'yield_change_7d', 'mfd_daily_yield', 'mfd_7daily_yield',
        'Interest_O_N', 'Interest_1_W', 'Interest_2_W', 'Interest_1_M',
        'purchase_lag_1', 'purchase_lag_2', 'purchase_lag_3', 'purchase_lag_7',
        'purchase_lag_14', 'purchase_lag_30', 'redeem_lag_1', 'redeem_lag_2',
        'redeem_lag_3', 'redeem_lag_7', 'redeem_lag_14', 'redeem_lag_30',
        'yield_lag_1', 'yield_lag_2', 'yield_lag_3', 'yield_lag_7',
        'yield_lag_14', 'yield_lag_30', 'purchase_ma_7', 'purchase_ma_14',
        'purchase_ma_30', 'redeem_ma_7', 'redeem_ma_14', 'redeem_ma_30',
        'yield_ma_7', 'yield_ma_14', 'yield_ma_30'
    ]
    
    X = train[features]
    y = train[target_col]
    
    # 数据标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 划分训练验证集
    X_train, X_val, y_train, y_val = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    # 初始化模型
    models = {
        'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42),
        'XGBoost': XGBRegressor(n_estimators=100, random_state=42),
        'LightGBM': LGBMRegressor(n_estimators=100, random_state=42),
        'GBDT': GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    
    # 训练和评估模型
    best_model = None
    best_score = float('inf')
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        score = np.sqrt(mean_squared_error(y_val, y_pred))
        print(f"{name} RMSE: {score}")
        
        if score < best_score:
            best_score = score
            best_model = model
    
    return best_model, scaler, features

# 5. 预测未来30天
# 修改后的预测未来30天函数
def predict_future(models, scalers, features, daily_data, start_date='2014-09-01', days=30):
    # 创建预测日期范围
    dates = pd.date_range(start=start_date, periods=days)
    future = pd.DataFrame({'report_date': dates})
    
    # 复制最近30天的历史数据作为缓冲区，用于计算滞后和移动平均
    history_buffer = daily_data.tail(60).copy()  # 取更多历史数据确保足够计算各种特征
    future_data = pd.concat([history_buffer, future], ignore_index=True)
    
    # 初始化所有特征列
    all_features = list(set(features['purchase'] + features['redeem']))
    for feature in all_features:
        if feature not in future_data.columns:
            future_data[feature] = np.nan
    
    # 填充已知历史数据的特征
    for i in range(len(history_buffer)):
        date = future_data.loc[i, 'report_date']
        future_data.loc[i, 'day_of_week'] = date.dayofweek
        future_data.loc[i, 'day_of_month'] = date.day
        future_data.loc[i, 'month'] = date.month
        future_data.loc[i, 'is_weekend'] = 1 if date.dayofweek >= 5 else 0
        future_data.loc[i, 'is_holiday'] = 1 if date in cn_holidays else 0
    
    # 计算历史数据的滞后和移动平均特征
    for lag in [1, 2, 3, 7, 14, 30]:
        future_data[f'purchase_lag_{lag}'] = future_data['total_purchase_amt'].shift(lag)
        future_data[f'redeem_lag_{lag}'] = future_data['total_redeem_amt'].shift(lag)
        future_data[f'yield_lag_{lag}'] = future_data['mfd_daily_yield'].shift(lag)
    
    for window in [7, 14, 30]:
        future_data[f'purchase_ma_{window}'] = future_data['total_purchase_amt'].rolling(window=window).mean()
        future_data[f'redeem_ma_{window}'] = future_data['total_redeem_amt'].rolling(window=window).mean()
        future_data[f'yield_ma_{window}'] = future_data['mfd_daily_yield'].rolling(window=window).mean()
    
    # 计算收益率变化
    future_data['yield_change'] = future_data['mfd_daily_yield'].diff()
    future_data['yield_change_7d'] = future_data['mfd_daily_yield'].diff(7)
    
    # 预测每一天
    start_idx = len(history_buffer)
    predictions_purchase = []
    predictions_redeem = []
    
    for i in range(start_idx, start_idx + days):
        # 设置时间特征
        date = future_data.loc[i, 'report_date']
        future_data.loc[i, 'day_of_week'] = date.dayofweek
        future_data.loc[i, 'day_of_month'] = date.day
        future_data.loc[i, 'month'] = date.month
        future_data.loc[i, 'is_weekend'] = 1 if date.dayofweek >= 5 else 0
        future_data.loc[i, 'is_holiday'] = 1 if date in cn_holidays else 0
        
        # 使用最近的收益率和利率数据
        future_data.loc[i, 'mfd_daily_yield'] = future_data.loc[i-1, 'mfd_daily_yield']
        future_data.loc[i, 'mfd_7daily_yield'] = future_data.loc[i-1, 'mfd_7daily_yield']
        future_data.loc[i, 'Interest_O_N'] = future_data.loc[i-1, 'Interest_O_N']
        future_data.loc[i, 'Interest_1_W'] = future_data.loc[i-1, 'Interest_1_W']
        future_data.loc[i, 'Interest_2_W'] = future_data.loc[i-1, 'Interest_2_W']
        future_data.loc[i, 'Interest_1_M'] = future_data.loc[i-1, 'Interest_1_M']
        
        # 计算收益率变化
        future_data.loc[i, 'yield_change'] = future_data.loc[i, 'mfd_daily_yield'] - future_data.loc[i-1, 'mfd_daily_yield']
        if i >= 7:
            future_data.loc[i, 'yield_change_7d'] = future_data.loc[i, 'mfd_daily_yield'] - future_data.loc[i-7, 'mfd_daily_yield']
        
        # 更新滞后特征（使用已知历史数据和已预测数据）
        for lag in [1, 2, 3, 7, 14, 30]:
            if i >= lag:
                future_data.loc[i, f'purchase_lag_{lag}'] = future_data.loc[i-lag, 'total_purchase_amt']
                future_data.loc[i, f'redeem_lag_{lag}'] = future_data.loc[i-lag, 'total_redeem_amt']
                future_data.loc[i, f'yield_lag_{lag}'] = future_data.loc[i-lag, 'mfd_daily_yield']
        
        # 更新移动平均特征
        for window in [7, 14, 30]:
            if i >= window - 1:
                future_data.loc[i, f'purchase_ma_{window}'] = future_data.loc[i-window+1:i, 'total_purchase_amt'].mean()
                future_data.loc[i, f'redeem_ma_{window}'] = future_data.loc[i-window+1:i, 'total_redeem_amt'].mean()
                future_data.loc[i, f'yield_ma_{window}'] = future_data.loc[i-window+1:i, 'mfd_daily_yield'].mean()
        
        # 准备特征数据
        X_pred_purchase = future_data.loc[i, features['purchase']].values.reshape(1, -1)
        X_pred_redeem = future_data.loc[i, features['redeem']].values.reshape(1, -1)
        
        # 处理缺失值
        X_pred_purchase = np.nan_to_num(X_pred_purchase, nan=0.0)
        X_pred_redeem = np.nan_to_num(X_pred_redeem, nan=0.0)
        
        X_pred_purchase_scaled = scalers['purchase'].transform(X_pred_purchase)
        X_pred_redeem_scaled = scalers['redeem'].transform(X_pred_redeem)
        
        # 预测
        pred_purchase = max(0, models['purchase'].predict(X_pred_purchase_scaled)[0])  # 确保非负
        pred_redeem = max(0, models['redeem'].predict(X_pred_redeem_scaled)[0])
        
        predictions_purchase.append(pred_purchase)
        predictions_redeem.append(pred_redeem)
        
        # 更新预测值到future_data中，用于后续预测
        future_data.loc[i, 'total_purchase_amt'] = pred_purchase
        future_data.loc[i, 'total_redeem_amt'] = pred_redeem
    
    # 创建结果DataFrame
    result = pd.DataFrame({
        'report_date': future_data.loc[start_idx:start_idx+days-1, 'report_date'].dt.strftime('%Y%m%d').values,
        'purchase': predictions_purchase,
        'redeem': predictions_redeem
    })
    
    return result


# 主函数
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    # 设置绘图风格
    sns.set(style="whitegrid")
    
    # 1. 加载数据
    user_profile, user_balance, mfd_interest, shibor = load_data()
    
    # 2. 特征工程
    daily_data = feature_engineering(user_balance, mfd_interest, shibor)
    
    # 3. 数据分割
    train, test = split_data(daily_data)
    
    # 4. 训练模型（分别训练申购和赎回模型）
    print("Training purchase model...")
    purchase_model, purchase_scaler, purchase_features = train_models(train, 'total_purchase_amt')
    
    print("\nTraining redeem model...")
    redeem_model, redeem_scaler, redeem_features = train_models(train, 'total_redeem_amt')
    
    # 5. 测试集预测（用于可视化）
    def predict_on_test(model, scaler, features, test_data, target_col):
        X = test_data[features]
        X_scaled = scaler.transform(X)
        y_pred = model.predict(X_scaled)
        return y_pred

    test['pred_purchase'] = predict_on_test(purchase_model, purchase_scaler, purchase_features, test, 'total_purchase_amt')
    test['pred_redeem'] = predict_on_test(redeem_model, redeem_scaler, redeem_features, test, 'total_redeem_amt')

    # 6. 预测未来30天
    models = {
        'purchase': purchase_model,
        'redeem': redeem_model
    }
    scalers = {
        'purchase': purchase_scaler,
        'redeem': redeem_scaler
    }
    features = {
        'purchase': purchase_features,
        'redeem': redeem_features
    }

    predictions = predict_future(models, scalers, features, daily_data)

    # 7. 可视化部分
    # 7.1 原始数据时间序列（最近90天）
    recent_data = daily_data.tail(90)
    plt.figure(figsize=(15, 6))
    plt.plot(recent_data['report_date'], recent_data['total_purchase_amt'], label='Actual Purchase', alpha=0.7)
    plt.plot(recent_data['report_date'], recent_data['total_redeem_amt'], label='Actual Redeem', alpha=0.7)
    plt.title('Daily Purchase and Redeem Amount (Recent 90 Days)')
    plt.xlabel('Date')
    plt.ylabel('Amount')
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    # 7.2 测试集预测效果
    plt.figure(figsize=(15, 6))
    plt.plot(test['report_date'], test['total_purchase_amt'], label='Actual Purchase', color='blue', alpha=0.7)
    plt.plot(test['report_date'], test['pred_purchase'], label='Predicted Purchase', linestyle='--', color='cyan')
    plt.plot(test['report_date'], test['total_redeem_amt'], label='Actual Redeem', color='orange', alpha=0.7)
    plt.plot(test['report_date'], test['pred_redeem'], label='Predicted Redeem', linestyle='--', color='red')
    plt.title('Model Prediction vs Actual on Test Set')
    plt.xlabel('Date')
    plt.ylabel('Amount')
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    # 7.3 未来30天预测（与最近历史数据对比）
    plt.figure(figsize=(15, 6))
    # 绘制最近30天的历史数据
    history_for_plot = daily_data.tail(30)
    plt.plot(history_for_plot['report_date'], history_for_plot['total_purchase_amt'], 
             label='Historical Purchase', color='blue', alpha=0.7)
    plt.plot(history_for_plot['report_date'], history_for_plot['total_redeem_amt'], 
             label='Historical Redeem', color='orange', alpha=0.7)
    
    # 绘制未来预测
    future_dates = pd.to_datetime(predictions['report_date'], format='%Y%m%d')
    plt.plot(future_dates, predictions['purchase'], 
             label='Predicted Purchase (Future)', marker='o', color='darkblue', linewidth=2)
    plt.plot(future_dates, predictions['redeem'], 
             label='Predicted Redeem (Future)', marker='s', color='darkorange', linewidth=2)
    
    plt.title('Future 30 Days Prediction vs Recent History')
    plt.xlabel('Date')
    plt.ylabel('Amount')
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 8. 保存结果
    predictions.to_csv('tc_comp_predict_table.csv', index=False)
    print("\nPredictions saved to tc_comp_predict_table.csv")

if __name__ == '__main__':
    main()