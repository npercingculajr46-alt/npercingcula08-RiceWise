from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px
from analytics import regression, forecast, inventory
st.set_page_config(page_title='RiceWise | Market Intelligence',page_icon='🌾',layout='wide')
st.markdown('''<style>.stApp{background:#f3f7f8} [data-testid="stMetric"]{background:white;border:1px solid #dbe5e8;border-left:5px solid #168578;border-radius:12px;padding:16px} [data-testid="stMetricValue"]{color:#168578;font-weight:700} h1,h2,h3{color:#173148}</style>''',unsafe_allow_html=True)
ROOT=Path(__file__).parent
@st.cache_data
def load():
    return tuple(pd.read_csv(ROOT/f) for f in ['daily_sales.csv','retailers.csv','rice_products.csv','suppliers.csv','supply_deliveries.csv'])
@st.cache_data(show_spinner='Training regression…')
def run_reg(d): return regression(d)
@st.cache_data(show_spinner='Computing forecasts…')
def run_fore(d,h): return forecast(d,h)
d,ret,prod,sup,deliveries=load(); d['date']=pd.to_datetime(d.date); deliveries['delivery_date']=pd.to_datetime(deliveries.delivery_date)
st.title('🌾 RiceWise | Rice Supply & Market Demand Intelligence')
st.caption('Lawrence C. Resomadero • BSIS • Agusan del Sur State University • Rosario, Agusan del Sur')
st.caption('Capstone 1 research prototype | Synthetic demonstration data, not actual market records or prices.')
st.sidebar.title('RiceWise')
st.sidebar.caption('Synthetic demonstration data')
r=st.sidebar.selectbox('Retailer',['All']+sorted(d.retailer_id.unique().tolist())); p=st.sidebar.selectbox('Rice product',['All']+sorted(d.rice_type.unique().tolist()))
page=st.sidebar.radio('Navigation',['Overview','Supply analysis','Demand analysis','Price monitoring','Regression','Forecasting','Inventory & restocking','Decision support & reports','Data explorer','Research information'])
f=d.copy();
if r!='All': f=f[f.retailer_id==r]
if p!='All': f=f[f.rice_type==p]
if f.empty: st.warning('No matching records.'); st.stop()
colors=['#168578','#d6a34b','#173148','#71969f','#9c7950','#769b65']
def chart(data,x,y,kind='bar',**kw):
    fig=getattr(px,kind)(data,x=x,y=y,color_discrete_sequence=colors,**kw); st.plotly_chart(fig,use_container_width=True)
def kpis(x):
    a,b,c,e=st.columns(4); a.metric('Rice sold',f'{x.quantity_sold_kg.sum():,.0f} kg'); b.metric('Estimated demand',f'{x.estimated_demand_kg.sum():,.0f} kg'); c.metric('Supply received',f'{x.supply_received_kg.sum():,.0f} kg'); e.metric('Demand fulfilled',f'{100*x.quantity_sold_kg.sum()/max(1,x.estimated_demand_kg.sum()):.2f}%')
def csv_download(x,name): st.download_button('Download '+name,x.to_csv(index=False).encode(),name+'.csv','text/csv')
if page=='Overview':
    kpis(f); monthly=f.groupby(pd.Grouper(key='date',freq='MS'))[['quantity_sold_kg','estimated_demand_kg','supply_received_kg']].sum().reset_index(); st.subheader('Monthly supply and demand'); chart(monthly,'date',['quantity_sold_kg','estimated_demand_kg','supply_received_kg'],'line',labels={'value':'Quantity (kg)','date':'Month','variable':'Measure'})
    by=f.groupby('rice_type')[['quantity_sold_kg','unmet_orders_kg']].sum().reset_index(); chart(by,'rice_type',['quantity_sold_kg','unmet_orders_kg'],labels={'value':'Quantity (kg)','rice_type':'Rice product'})
    st.info(f"In the simulated records, {f.unmet_orders_kg.sum():,.0f} kg of attempted demand was unfulfilled. Review product-level replenishment needs rather than treating aggregate supply as interchangeable across products.")
elif page=='Supply analysis':
    g=deliveries[deliveries.retailer_id.isin(f.retailer_id.unique()) & deliveries.product_id.isin(f.product_id.unique())]; summary=g.groupby('supplier_id').agg(deliveries=('delivery_id','count'),received_kg=('quantity_received_kg','sum'),mean_lead_days=('delivery_days','mean')).reset_index().merge(sup[['supplier_id','supplier_name']],on='supplier_id',how='left'); st.subheader('Supplier delivery performance'); chart(summary,'supplier_name','received_kg'); chart(summary,'supplier_name','mean_lead_days'); st.dataframe(summary); st.caption('Completed deliveries only; excluded outstanding orders may affect comparisons.'); csv_download(summary,'supplier_summary')
elif page=='Demand analysis':
    kpis(f); g=f.groupby('rice_type')[['estimated_demand_kg','quantity_sold_kg','unmet_orders_kg']].sum().reset_index(); chart(g,'rice_type',['estimated_demand_kg','quantity_sold_kg'],barmode='group'); st.dataframe(g); st.caption('Estimated demand includes simulated unmet orders; real sales alone do not measure total demand.')
elif page=='Price monitoring':
    g=f.groupby([pd.Grouper(key='date',freq='MS'),'rice_type'])[['purchase_price','selling_price']].mean().reset_index(); chart(g,'date','selling_price','line',color='rice_type',labels={'selling_price':'Mean retail price (PHP/kg)'}); st.dataframe(g); st.caption('Prices are simulated. Purchase price is a reference, not inventory cost or profit.'); csv_download(g,'price_summary')
elif page=='Regression':
    st.subheader('Random Forest | next-day demand estimation'); st.caption('Global model, chronological 80/20 split. Uses calendar, retailer/product IDs and lagged sales only; no same-day demand or closing inventory leakage. Test uses observed prior-day sales, not recursive multi-day prediction.')
    out,scores,imp=run_reg(d); st.dataframe(scores.round(3)); z=out[out.retailer_id.isin(f.retailer_id.unique()) & out.product_id.isin(f.product_id.unique())]; g=z.groupby('date')[['estimated_demand_kg','prediction']].sum().reset_index(); chart(g,'date',['estimated_demand_kg','prediction'],'line'); st.subheader('Feature importance (not causal effects)'); chart(imp.head(12).rename('importance').rename_axis('feature').reset_index(),'importance','feature',orientation='h'); st.caption('Scores refer to the full synthetic test set; the chart follows the selected filters.'); csv_download(z,'regression_predictions')
elif page=='Forecasting':
    h=st.slider('Forecast days',7,90,30); y,back,future,scores=run_fore(f,h); st.subheader('Exponential smoothing with weekly seasonality'); st.dataframe(scores.round(3)); st.info('Exponential smoothing has lower holdout MAE than the weekly baseline.' if scores.iloc[0,0]<scores.iloc[1,0] else 'The weekly baseline matches or outperforms exponential smoothing on holdout MAE. Treat the forecast as experimental and review model selection before operational use.'); hist=y.tail(120).rename('Historical'); g=pd.concat([hist,future.rename('Forecast')],axis=1).rename_axis('date').reset_index(); chart(g,'date',['Historical','Forecast'],'line'); st.metric('Projected demand over horizon',f'{future.sum():,.0f} kg'); st.subheader('Held-out forecast evaluation'); chart(back.rename_axis('date').reset_index(),'date',['Actual','Forecast'],'line'); st.caption('Fixed-origin historical holdout; forecast starts after the last dataset date (December 2025), not today.'); csv_download(future.rename('forecast_kg').rename_axis('date').reset_index(),'demand_forecast')
elif page in ['Inventory & restocking','Decision support & reports']:
    st.subheader('Inventory and replenishment planning'); a,b=st.columns(2); days=a.slider('Planning / lead-time days',1,30,7); safety=b.slider('Extra safety-stock days',0,14,2); inv=inventory(f,days,safety); st.metric('Suggested total order',f'{inv.suggested_order_kg.sum():,.0f} kg'); st.dataframe(inv.round(2),use_container_width=True); st.caption('Uses latest closing stock and trailing 28-day simulated demand. Assumes no inbound orders; verify stock on order, budget, storage, lead times and supplier availability before purchasing.'); top=inv.iloc[0]; st.info(f"Highest suggested replenishment: {top.retailer_id} / {top.rice_type}, {top.suggested_order_kg:,.0f} kg. Review actual stock and inbound deliveries first."); csv_download(inv,'restocking_report')
    if page=='Decision support & reports':
        report=f'RiceWise | Synthetic demonstration\nRetailer: {r}\nProduct: {p}\nSold: {f.quantity_sold_kg.sum():,.0f} kg\nUnmet demand: {f.unmet_orders_kg.sum():,.0f} kg\nSuggested replenishment: {inv.suggested_order_kg.sum():,.0f} kg\nReview pending deliveries and actual inventory before ordering. No actual Rosario market findings.'; st.text(report); st.download_button('Download executive report',report,'ricewise_report.txt','text/plain')
elif page=='Data explorer':
    st.subheader('Bundled data'); tables={'Daily sales (filtered)':f,'Retailers':ret,'Rice products':prod,'Suppliers':sup,'Deliveries':deliveries}; name=st.selectbox('Dataset',list(tables)); x=tables[name]; st.write(f'{len(x):,} records'); st.dataframe(x.head(1000),use_container_width=True); csv_download(x,'ricewise_data')
else:
    st.header('Research information'); st.markdown('**Rice Product Supply and Market Demand Pattern Analysis Using Data Mining with an Interactive Decision Support Dashboard in Rosario, Agusan del Sur**'); st.write('Researcher: Lawrence C. Resomadero\n\nBachelor of Science in Information Systems\n\nAgusan del Sur State University'); st.write('Methods: Random Forest Regression and Exponential Smoothing. The prototype supports inventory planning and demand analysis; actual research requires authorized retailer records.'); st.write('References: Breiman (2001), Random Forests; Hyndman & Athanasopoulos (2021), Forecasting: Principles and Practice.'); st.markdown('[Forecasting textbook](https://otexts.com/fpp3/)')
