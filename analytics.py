import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.holtwinters import ExponentialSmoothing

def metrics(y,p):
    y,p=np.asarray(y),np.asarray(p)
    mask=y!=0
    return {'MAE (kg)':mean_absolute_error(y,p),'RMSE (kg)':np.sqrt(mean_squared_error(y,p)), 'R²':r2_score(y,p) if len(y)>1 else np.nan,'MAPE (%)':np.mean(np.abs((y[mask]-p[mask])/y[mask]))*100 if mask.any() else np.nan}

def regression(df):
    d=df.sort_values(['retailer_id','product_id','date']).copy()
    d['weekday']=d.date.dt.dayofweek; d['month']=d.date.dt.month
    d['lag7']=d.groupby(['retailer_id','product_id']).quantity_sold_kg.shift(7)
    d['lag1']=d.groupby(['retailer_id','product_id']).quantity_sold_kg.shift(1)
    d=d.dropna(subset=['lag7','lag1'])
    X=pd.get_dummies(d[['retailer_id','product_id','weekday','month','lag7','lag1']],columns=['retailer_id','product_id'],dtype=float)
    dates=sorted(d.date.unique()); split=dates[int(len(dates)*.8)]
    train=d.date<split; test=~train
    model=RandomForestRegressor(n_estimators=70,max_depth=12,min_samples_leaf=5,n_jobs=2,random_state=42)
    model.fit(X.loc[train],d.loc[train,'estimated_demand_kg'])
    out=d.loc[test,['date','retailer_id','product_id','estimated_demand_kg','lag7']].copy()
    out['prediction']=model.predict(X.loc[test]); out['baseline']=out.lag7
    scores=pd.DataFrame({'Random Forest':metrics(out.estimated_demand_kg,out.prediction),'7-day sales baseline':metrics(out.estimated_demand_kg,out.baseline)}).T
    importance=pd.Series(model.feature_importances_,index=X.columns).sort_values(ascending=False)
    return out,scores,importance

def forecast(df,horizon=30):
    y=df.groupby('date').estimated_demand_kg.sum().asfreq('D')
    if y.isna().any() or len(y)<35: raise ValueError('Forecasting requires at least 35 consecutive daily observations.')
    n=min(60,max(7,len(y)//5)); train=y.iloc[:-n]; test=y.iloc[-n:]
    def fit(s): return ExponentialSmoothing(s,trend='add',damped_trend=True,seasonal='add',seasonal_periods=7,initialization_method='estimated').fit(optimized=True)
    pred=fit(train).forecast(n).clip(lower=0); baseline=np.resize(train.iloc[-7:].values,n)
    scores=pd.DataFrame({'Exponential smoothing':metrics(test,pred),'Weekly seasonal naive':metrics(test,baseline)}).T
    future=fit(y).forecast(horizon).clip(lower=0)
    return y,pd.DataFrame({'Actual':test,'Forecast':pred}),future,scores

def inventory(df,days=7,safety=2):
    last=df.date.max(); recent=df[df.date>last-pd.Timedelta(days=28)]
    keys=['retailer_id','product_id','rice_type']
    rates=recent.groupby(keys).estimated_demand_kg.mean().rename('daily_demand_kg')
    stock=df.sort_values('date').groupby(keys).tail(1).set_index(keys).remaining_stock_kg.rename('closing_stock_kg')
    out=pd.concat([rates,stock],axis=1).dropna().reset_index()
    out['target_stock_kg']=np.ceil(out.daily_demand_kg*(days+safety))
    out['suggested_order_kg']=(out.target_stock_kg-out.closing_stock_kg).clip(lower=0)
    out['coverage_days']=out.closing_stock_kg/out.daily_demand_kg.replace(0,np.nan)
    return out.sort_values('suggested_order_kg',ascending=False)
