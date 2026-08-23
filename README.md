# NSE Single SME Stock Full Volume Scanner

Deploy-ready Streamlit web app.

## Main columns
Date, Traded Value (Cr), Open, High, Low, Close, 1D%, 5D%, 22D%, 66D%,
Volume, 20D Avg Volume, Volume Surge, Trades, Trade Surge,
Delivery Qty, Delivery %, Delivery Surge, Avg Traded Price,
Close Position %, Score and Signal.

## Deploy
1. Upload all files to a GitHub repository.
2. Open Streamlit Community Cloud.
3. Create App.
4. Select repository.
5. Entrypoint: streamlit_app.py
6. Deploy.

## SME defaults
Volume Surge >= 2X
Amount Surge >= 2X
Trade Surge >= 1.5X
Delivery Surge >= 2X
Delivery % >= 40%
