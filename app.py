from flask import Flask, jsonify, request, send_file
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from flask_cors import CORS
import json

app = Flask(__name__)
CORS(app)

# Load main data (adjust as needed)
df = pd.read_csv('merged_data.csv', low_memory=False)

def get_sales_trend():
    # Example: group by year, sum sales
    sales_trend = df.groupby('Year')['EV_Sales'].sum().reset_index()
    return sales_trend.to_dict(orient='records')

def get_state_city_adoption():
    # Example: group by state/city, sum sales
    state_trend = df.groupby('State')['EV_Sales'].sum().reset_index().sort_values('EV_Sales', ascending=False).head(10)
    city_trend = df.groupby('City')['EV_Sales'].sum().reset_index().sort_values('EV_Sales', ascending=False).head(10)
    return {
        'state': state_trend.to_dict(orient='records'),
        'city': city_trend.to_dict(orient='records')
    }

def get_future_predictions():
    # Simple linear regression for future sales prediction
    sales_trend = df.groupby('Year')['EV_Sales'].sum().reset_index()
    X = sales_trend['Year'].values.reshape(-1, 1)
    y = sales_trend['EV_Sales'].values
    model = LinearRegression()
    model.fit(X, y)
    future_years = np.arange(df['Year'].max() + 1, df['Year'].max() + 6).reshape(-1, 1)
    predictions = model.predict(future_years)
    return {
        'years': future_years.flatten().tolist(),
        'predictions': predictions.astype(int).tolist()
    }

def get_top_categories():
    # Example: group by vehicle category
    if 'Category' in df.columns:
        cat_trend = df.groupby('Category')['EV_Sales'].sum().reset_index().sort_values('EV_Sales', ascending=False).head(5)
        return cat_trend.to_dict(orient='records')
    else:
        return []

def load_dashboard_data():
    with open('ev_dashboard_data.json', 'r') as f:
        return json.load(f)

def load_sales_predictions_csv():
    return pd.read_csv('ev_sales_predictions.csv').to_dict(orient='records')

@app.route('/api/sales_trend')
def api_sales_trend():
    return jsonify(get_sales_trend())

@app.route('/api/state_city_adoption')
def api_state_city_adoption():
    return jsonify(get_state_city_adoption())

@app.route('/api/prediction')
def api_prediction():
    return jsonify(get_future_predictions())

@app.route('/api/top_categories')
def api_top_categories():
    return jsonify(get_top_categories())

@app.route('/api/dashboard_data')
def api_dashboard_data():
    return jsonify(load_dashboard_data())

@app.route('/api/sales_predictions_csv')
def api_sales_predictions_csv():
    return jsonify(load_sales_predictions_csv())

@app.route('/api/plot/<plot_name>')
def api_plot(plot_name):
    # Serve saved plot images
    plot_path = f'{plot_name}.png'
    try:
        return send_file(plot_path, mimetype='image/png')
    except Exception as e:
        return jsonify({'error': str(e)}), 404

if __name__ == '__main__':
    app.run(debug=True)
