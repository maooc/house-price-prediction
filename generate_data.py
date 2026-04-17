import numpy as np
import pandas as pd
import os

def generate_house_data(n_samples=5000, seed=42):
    np.random.seed(seed)
    
    house_ids = [f'HOUSE_{i:05d}' for i in range(1, n_samples + 1)]
    
    sqft_living = np.random.normal(2000, 800, n_samples)
    sqft_living = np.clip(sqft_living, 500, 8000).astype(int)
    
    sqft_lot = sqft_living * np.random.uniform(2, 8, n_samples)
    sqft_lot = np.clip(sqft_lot, 1000, 50000).astype(int)
    
    bedrooms = np.random.choice([1, 2, 3, 4, 5, 6], n_samples, p=[0.05, 0.2, 0.35, 0.25, 0.1, 0.05])
    
    bathrooms = bedrooms * np.random.uniform(0.5, 1.5, n_samples)
    bathrooms = np.clip(bathrooms, 1, 5).round(1)
    
    floors = np.random.choice([1, 1.5, 2, 2.5, 3], n_samples, p=[0.3, 0.15, 0.35, 0.1, 0.1])
    
    waterfront = np.random.choice([0, 1], n_samples, p=[0.99, 0.01])
    
    view = np.random.choice([0, 1, 2, 3, 4], n_samples, p=[0.7, 0.15, 0.08, 0.05, 0.02])
    
    condition = np.random.choice([1, 2, 3, 4, 5], n_samples, p=[0.05, 0.1, 0.3, 0.35, 0.2])
    
    grade = np.random.choice(range(1, 13), n_samples, 
                             p=[0.01, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.2, 0.12, 0.07, 0.03, 0.02])
    
    sqft_above = sqft_living * np.random.uniform(0.7, 1.0, n_samples)
    sqft_above = np.clip(sqft_above, 300, 6000).astype(int)
    
    sqft_basement = sqft_living - sqft_above
    sqft_basement = np.clip(sqft_basement, 0, 3000).astype(int)
    
    yr_built = np.random.randint(1900, 2024, n_samples)
    
    yr_renovated = np.zeros(n_samples, dtype=int)
    renovation_mask = (yr_built < 2000) & (np.random.random(n_samples) < 0.3)
    yr_renovated[renovation_mask] = np.random.randint(1990, 2024, renovation_mask.sum())
    
    zipcode = np.random.choice(range(98000, 98200), n_samples)
    
    lat = np.random.uniform(47.1, 47.8, n_samples)
    
    long = np.random.uniform(-122.5, -121.3, n_samples)
    
    sqft_living15 = sqft_living + np.random.normal(0, 200, n_samples)
    sqft_living15 = np.clip(sqft_living15, 500, 8000).astype(int)
    
    sqft_lot15 = sqft_lot + np.random.normal(0, 2000, n_samples)
    sqft_lot15 = np.clip(sqft_lot15, 1000, 50000).astype(int)
    
    base_price = 200000
    
    price = np.zeros(n_samples)
    price += sqft_living * 150
    price += bedrooms * 15000
    price += bathrooms * 20000
    price += waterfront * 500000
    price += view * 50000
    price += condition * 20000
    price += grade * 30000
    price += (2024 - yr_built) * -500
    price[yr_renovated > 0] += (yr_renovated[yr_renovated > 0] - 1990) * 1000
    price += lat * 100000
    price += np.abs(long + 122) * 50000
    
    price = base_price + price
    price = price * np.random.uniform(0.8, 1.2, n_samples)
    price = np.clip(price, 50000, 10000000).astype(int)
    
    df = pd.DataFrame({
        'HouseId': house_ids,
        'SqftLiving': sqft_living,
        'SqftLot': sqft_lot,
        'Bedrooms': bedrooms,
        'Bathrooms': bathrooms,
        'Floors': floors,
        'Waterfront': waterfront,
        'View': view,
        'Condition': condition,
        'Grade': grade,
        'SqftAbove': sqft_above,
        'SqftBasement': sqft_basement,
        'YrBuilt': yr_built,
        'YrRenovated': yr_renovated,
        'Zipcode': zipcode,
        'Lat': lat,
        'Long': long,
        'SqftLiving15': sqft_living15,
        'SqftLot15': sqft_lot15,
        'Price': price
    })
    
    return df

if __name__ == '__main__':
    os.makedirs('datasets', exist_ok=True)
    
    train_data = generate_house_data(n_samples=5000, seed=42)
    train_data.to_csv('datasets/train.csv', index=False)
    print(f"训练集已生成: {len(train_data)} 条记录")
    print(f"平均房价: ${train_data['Price'].mean():,.0f}")
    print(f"房价范围: ${train_data['Price'].min():,} - ${train_data['Price'].max():,}")
    
    test_data = generate_house_data(n_samples=1000, seed=123)
    test_data.to_csv('datasets/test.csv', index=False)
    print(f"\n测试集已生成: {len(test_data)} 条记录")
    print(f"平均房价: ${test_data['Price'].mean():,.0f}")
    
    print("\n数据集特征:")
    print(train_data.describe())
    print("\n房价分布:")
    print(train_data['Price'].describe())
