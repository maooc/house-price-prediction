from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import json
import os

app = Flask(__name__)
CORS(app)

MODEL_DIR = os.environ.get('MODEL_DIR', 'models')

class HousePricePredictorAPI:
    def __init__(self, model_dir):
        self.model = joblib.load(f'{model_dir}/model.joblib')
        self.scaler = joblib.load(f'{model_dir}/scaler.joblib')
        
        with open(f'{model_dir}/metadata.json', 'r') as f:
            self.metadata = json.load(f)
            self.feature_names = self.metadata['feature_names']
    
    def feature_engineering(self, df):
        df = df.copy()
        
        df['HouseAge'] = 2024 - df['YrBuilt']
        df['YearsSinceRenovation'] = np.where(
            df['YrRenovated'] > 0,
            2024 - df['YrRenovated'],
            df['HouseAge']
        )
        df['HasBeenRenovated'] = (df['YrRenovated'] > 0).astype(int)
        
        df['TotalRooms'] = df['Bedrooms'] + df['Bathrooms']
        df['BedBathRatio'] = df['Bedrooms'] / (df['Bathrooms'] + 0.1)
        
        df['LivingToLotRatio'] = df['SqftLiving'] / (df['SqftLot'] + 1)
        
        df['BasementRatio'] = df['SqftBasement'] / (df['SqftLiving'] + 1)
        
        return df
    
    def preprocess(self, data):
        df = pd.DataFrame([data])
        
        df = self.feature_engineering(df)
        
        zipcode = df['Zipcode'].iloc[0]
        zipcode_cols = [col for col in self.feature_names if col.startswith('Zip_')]
        
        for col in zipcode_cols:
            df[col] = 1 if col == f'Zip_{zipcode}' else 0
        
        df = df.drop('Zipcode', axis=1)
        
        for col in self.feature_names:
            if col not in df.columns:
                df[col] = 0
        
        df = df[self.feature_names]
        
        return df
    
    def predict(self, data):
        X = self.preprocess(data)
        
        prediction = self.model.predict(X)[0]
        
        return {
            'predicted_price': float(prediction),
            'predicted_price_formatted': f'${prediction:,.0f}',
            'price_range': {
                'low': float(prediction * 0.9),
                'high': float(prediction * 1.1)
            }
        }

predictor = None

def get_predictor():
    global predictor
    if predictor is None:
        predictor = HousePricePredictorAPI(MODEL_DIR)
    return predictor

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy', 'model': 'loaded'})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        required_fields = ['SqftLiving', 'SqftLot', 'Bedrooms', 'Bathrooms', 
                          'Floors', 'Waterfront', 'View', 'Condition', 'Grade',
                          'SqftAbove', 'SqftBasement', 'YrBuilt', 'YrRenovated',
                          'Zipcode', 'Lat', 'Long', 'SqftLiving15', 'SqftLot15']
        
        missing_fields = [f for f in required_fields if f not in data]
        if missing_fields:
            return jsonify({
                'error': f'缺少必要字段: {missing_fields}'
            }), 400
        
        result = get_predictor().predict(data)
        
        return jsonify({
            'success': True,
            'result': result
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    try:
        data = request.get_json()
        
        if not isinstance(data, list):
            return jsonify({
                'error': '请求数据必须是数组格式'
            }), 400
        
        results = []
        for item in data:
            result = get_predictor().predict(item)
            results.append(result)
        
        return jsonify({
            'success': True,
            'results': results,
            'total': len(results)
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/model_info', methods=['GET'])
def model_info():
    return jsonify({
        'model_name': get_predictor().metadata['model_name'],
        'feature_count': len(get_predictor().feature_names),
        'api_version': '1.0.0'
    })

@app.route('/estimate_simple', methods=['POST'])
def estimate_simple():
    try:
        data = request.get_json()
        
        defaults = {
            'SqftLot': data.get('SqftLiving', 2000) * 4,
            'Bedrooms': 3,
            'Bathrooms': 2,
            'Floors': 2,
            'Waterfront': 0,
            'View': 0,
            'Condition': 3,
            'Grade': 7,
            'SqftAbove': data.get('SqftLiving', 2000),
            'SqftBasement': 0,
            'YrBuilt': 1990,
            'YrRenovated': 0,
            'Zipcode': 98100,
            'Lat': 47.5,
            'Long': -122.0,
            'SqftLiving15': data.get('SqftLiving', 2000),
            'SqftLot15': data.get('SqftLot', 8000)
        }
        
        for key in ['SqftLiving', 'Bedrooms', 'Bathrooms', 'Condition', 'Grade', 'YrBuilt']:
            if key in data:
                defaults[key] = data[key]
        
        result = get_predictor().predict(defaults)
        
        return jsonify({
            'success': True,
            'result': result,
            'note': '使用简化输入，部分特征使用默认值'
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5001))
    app.run(host='0.0.0.0', port=port, debug=False)
