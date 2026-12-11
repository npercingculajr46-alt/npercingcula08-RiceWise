# RiceWise
Capstone 1 prototype — Lawrence C. Resomadero, Agusan del Sur State University.
All bundled records are synthetic. Do not interpret results as local research findings.
## Deploy
Extract the ZIP, upload all files to a GitHub repository (including the optional .streamlit folder), then visit https://share.streamlit.io and select the repository, main branch and app.py. Locally: pip install -r requirements.txt; streamlit run app.py.
Regression uses historical lagged sales, calendar and retailer/product identifiers, chronological testing and a weekly lag baseline. Forecasting uses weekly seasonal exponential smoothing and a fixed-origin holdout. Inventory estimates assume no inbound orders. The app is read-only and uses bundled data; it is not a live inventory transaction system.
