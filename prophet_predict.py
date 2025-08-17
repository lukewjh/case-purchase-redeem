import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt

# 读取数据
df = pd.read_csv('user_balance_table.csv', encoding='utf-8')
df['report_date'] = pd.to_datetime(df['report_date'], format='%Y%m%d')

# 按天汇总申购和赎回
trend = df.groupby('report_date')[['total_purchase_amt','total_redeem_amt']].sum().reset_index()

# 截取 2014-03-01 之后
trend = trend[trend['report_date'] >= '2014-03-01']

# Prophet要求的列名：ds(日期)、y(值)
df_purchase = trend[['report_date','total_purchase_amt']].rename(columns={'report_date':'ds','total_purchase_amt':'y'})
df_redeem = trend[['report_date','total_redeem_amt']].rename(columns={'report_date':'ds','total_redeem_amt':'y'})

# 建立并拟合 Prophet 模型
m_purchase = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=False)
m_purchase.fit(df_purchase)

m_redeem = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=False)
m_redeem.fit(df_redeem)

# 构建预测日期：2014-09-01 至 2014-09-30
future_dates = pd.date_range(start='2014-09-01', end='2014-09-30')
future_df = pd.DataFrame({'ds': future_dates})

# 预测
forecast_purchase = m_purchase.predict(future_df)
forecast_redeem = m_redeem.predict(future_df)

# 输出预测
pred_df = pd.DataFrame({
    'report_date': forecast_purchase['ds'].dt.strftime('%Y%m%d'),
    'purchase': forecast_purchase['yhat'].astype(int),
    'redeem': forecast_redeem['yhat'].astype(int)
})

pred_df.to_csv('prophet_predict_201409.csv', index=False, encoding='utf-8')
print('预测结果已写入 prophet_predict_201409.csv')

# 可视化
plt.figure(figsize=(12,6))
plt.plot(df_purchase['ds'], df_purchase['y'], label='历史申购', color='blue')
plt.plot(forecast_purchase['ds'], forecast_purchase['yhat'], '--', label='2014年9月申购预测', color='orange')
plt.plot(forecast_redeem['ds'], forecast_redeem['yhat'], ':', label='2014年9月赎回预测', color='green')
plt.xlabel('日期')
plt.ylabel('金额（分）')
plt.title('申购与赎回金额 Prophet 预测')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
