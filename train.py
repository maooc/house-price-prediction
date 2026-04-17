import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    mean_absolute_percentage_error
)
import joblib
import os
import json
import warnings
warnings.filterwarnings('ignore')

class HousePricePredictor:
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.best_model = None
        self.best_model_name = None
        self.feature_names = None
        self.target_scaler = StandardScaler()
        
    def load_data(self, filepath):
        df = pd.read_csv(filepath)
        print(f"加载数据: {len(df)} 条记录")
        return df
    
    def feature_engineering(self, df):
        df = df.copy()
        
        df['HouseAge'] = 2024 - df['YrBuilt']
        df['YearsSinceRenovation'] = np.where(
            df['YrRenovated'] > 0,
            2024 - df['YrRenovated'],
            df['HouseAge']
        )
        df['HasBeenRenovated'] = (df['YrRenovated'] > 0).astype(int)
        
        df['PricePerSqft'] = df['Price'] / df['SqftLiving']
        
        df['TotalRooms'] = df['Bedrooms'] + df['Bathrooms']
        df['BedBathRatio'] = df['Bedrooms'] / (df['Bathrooms'] + 0.1)
        
        df['LivingToLotRatio'] = df['SqftLiving'] / (df['SqftLot'] + 1)
        
        df['BasementRatio'] = df['SqftBasement'] / (df['SqftLiving'] + 1)
        
        return df
    
    def preprocess(self, df, fit=False):
        df = df.copy()
        
        if 'HouseId' in df.columns:
            df = df.drop('HouseId', axis=1)
        
        df = self.feature_engineering(df)
        
        if 'PricePerSqft' in df.columns:
            df = df.drop('PricePerSqft', axis=1)
        
        zipcode_dummies = pd.get_dummies(df['Zipcode'], prefix='Zip')
        df = pd.concat([df, zipcode_dummies], axis=1)
        df = df.drop('Zipcode', axis=1)
        
        if fit:
            self.feature_names = [col for col in df.columns if col != 'Price']
        
        for col in df.columns:
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())
        
        return df
    
    def train_models(self, X_train, y_train):
        print("\n开始训练模型...")
        
        self.models = {
            'LinearRegression': LinearRegression(),
            'Ridge': Ridge(alpha=1.0),
            'Lasso': Lasso(alpha=1.0),
            'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            'GradientBoosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
        }
        
        results = {}
        
        for name, model in self.models.items():
            print(f"\n训练 {name}...")
            
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='neg_mean_absolute_error')
            mae_scores = -cv_scores
            print(f"交叉验证 MAE: {mae_scores.mean():,.0f} (+/- {mae_scores.std():,.0f})")
            
            model.fit(X_train, y_train)
            results[name] = {
                'cv_mean': mae_scores.mean(),
                'cv_std': mae_scores.std()
            }
        
        best_name = min(results, key=lambda x: results[x]['cv_mean'])
        self.best_model = self.models[best_name]
        self.best_model_name = best_name
        
        print(f"\n最佳模型: {best_name}")
        
        return results
    
    def tune_hyperparameters(self, X_train, y_train):
        print(f"\n对 {self.best_model_name} 进行超参数调优...")
        
        if self.best_model_name == 'RandomForest':
            param_grid = {
                'n_estimators': [100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2]
            }
        elif self.best_model_name == 'GradientBoosting':
            param_grid = {
                'n_estimators': [100, 200],
                'learning_rate': [0.05, 0.1],
                'max_depth': [3, 5, 7]
            }
        else:
            print("当前最佳模型使用默认参数")
            return
        
        grid_search = GridSearchCV(
            self.best_model, param_grid, cv=5, 
            scoring='neg_mean_absolute_error', n_jobs=-1
        )
        grid_search.fit(X_train, y_train)
        
        self.best_model = grid_search.best_estimator_
        print(f"最佳参数: {grid_search.best_params_}")
        print(f"最佳 MAE: {-grid_search.best_score_:,.0f}")
    
    def evaluate(self, X_test, y_test):
        y_pred = self.best_model.predict(X_test)
        
        metrics = {
            'mae': mean_absolute_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'r2': r2_score(y_test, y_pred),
            'mape': mean_absolute_percentage_error(y_test, y_pred) * 100
        }
        
        print("\n模型评估结果:")
        print(f"平均绝对误差 (MAE): ${metrics['mae']:,.0f}")
        print(f"均方根误差 (RMSE): ${metrics['rmse']:,.0f}")
        print(f"R² 分数: {metrics['r2']:.4f}")
        print(f"平均绝对百分比误差 (MAPE): {metrics['mape']:.2f}%")
        
        self.plot_predictions(y_test, y_pred)
        self.plot_residuals(y_test, y_pred)
        self.plot_feature_importance()
        
        return metrics
    
    def plot_predictions(self, y_true, y_pred):
        plt.figure(figsize=(10, 8))
        plt.scatter(y_true, y_pred, alpha=0.5)
        plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        plt.xlabel('实际价格 ($)')
        plt.ylabel('预测价格 ($)')
        plt.title('实际价格 vs 预测价格')
        plt.tight_layout()
        plt.savefig('predictions.png', dpi=150)
        plt.close()
        print("预测对比图已保存: predictions.png")
    
    def plot_residuals(self, y_true, y_pred):
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].scatter(y_pred, residuals, alpha=0.5)
        axes[0].axhline(y=0, color='r', linestyle='--')
        axes[0].set_xlabel('预测价格 ($)')
        axes[0].set_ylabel('残差')
        axes[0].set_title('残差分布')
        
        axes[1].hist(residuals, bins=50, edgecolor='black')
        axes[1].set_xlabel('残差')
        axes[1].set_ylabel('频数')
        axes[1].set_title('残差直方图')
        
        plt.tight_layout()
        plt.savefig('residuals.png', dpi=150)
        plt.close()
        print("残差分析图已保存: residuals.png")
    
    def plot_feature_importance(self):
        if hasattr(self.best_model, 'feature_importances_'):
            importance = self.best_model.feature_importances_
            
            feature_importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': importance
            }).sort_values('importance', ascending=False)
            
            plt.figure(figsize=(12, 8))
            plt.barh(range(20), feature_importance['importance'].head(20))
            plt.yticks(range(20), feature_importance['feature'].head(20))
            plt.xlabel('重要性')
            plt.title('特征重要性 Top 20')
            plt.tight_layout()
            plt.savefig('feature_importance.png', dpi=150)
            plt.close()
            print("特征重要性图已保存: feature_importance.png")
            
            print("\nTop 10 重要特征:")
            print(feature_importance.head(10).to_string(index=False))
    
    def save_model(self, model_dir='models'):
        os.makedirs(model_dir, exist_ok=True)
        
        joblib.dump(self.best_model, f'{model_dir}/model.joblib')
        joblib.dump(self.scaler, f'{model_dir}/scaler.joblib')
        
        metadata = {
            'model_name': self.best_model_name,
            'feature_names': self.feature_names
        }
        with open(f'{model_dir}/metadata.json', 'w') as f:
            json.dump(metadata, f)
        
        print(f"\n模型已保存到 {model_dir}/")
    
    def load_model(self, model_dir='models'):
        self.best_model = joblib.load(f'{model_dir}/model.joblib')
        self.scaler = joblib.load(f'{model_dir}/scaler.joblib')
        
        with open(f'{model_dir}/metadata.json', 'r') as f:
            metadata = json.load(f)
            self.best_model_name = metadata['model_name']
            self.feature_names = metadata['feature_names']
        
        print(f"模型已从 {model_dir}/ 加载")
    
    def predict(self, data):
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        else:
            df = data.copy()
        
        df = self.preprocess(df, fit=False)
        
        missing_cols = set(self.feature_names) - set(df.columns)
        for col in missing_cols:
            df[col] = 0
        
        df = df[self.feature_names]
        
        prediction = self.best_model.predict(df)
        
        return {
            'predicted_price': float(prediction[0])
        }

def main():
    predictor = HousePricePredictor()
    
    train_df = predictor.load_data('datasets/train.csv')
    test_df = predictor.load_data('datasets/test.csv')
    
    X_train = predictor.preprocess(train_df.drop('Price', axis=1), fit=True)
    y_train = train_df['Price']
    
    X_test = predictor.preprocess(test_df.drop('Price', axis=1), fit=False)
    y_test = test_df['Price']
    
    predictor.train_models(X_train, y_train)
    
    predictor.tune_hyperparameters(X_train, y_train)
    
    metrics = predictor.evaluate(X_test, y_test)
    
    predictor.save_model()
    
    print("\n训练完成!")
    return predictor

if __name__ == '__main__':
    main()
