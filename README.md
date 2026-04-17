# 房价预测系统

基于 scikit-learn 的房价预测系统，提供完整的模型训练和 REST API 服务。

## 项目结构

```
house-price-prediction/
├── app.py              # Flask API 服务
├── train.py            # 模型训练脚本
├── generate_data.py    # 数据生成脚本
├── requirements.txt    # Python 依赖
├── Dockerfile          # Docker 配置
├── datasets/           # 数据目录
│   ├── train.csv
│   └── test.csv
└── models/             # 模型目录
    ├── model.joblib
    ├── scaler.joblib
    └── metadata.json
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 生成数据

```bash
python generate_data.py
```

### 3. 训练模型

```bash
python train.py
```

训练完成后会生成：
- `models/model.joblib` - 最佳模型
- `models/scaler.joblib` - 数据标准化器
- `predictions.png` - 预测对比图
- `residuals.png` - 残差分析图
- `feature_importance.png` - 特征重要性

### 4. 启动 API 服务

```bash
python app.py
```

服务将在 `http://localhost:5001` 启动。

## API 接口

### 健康检查

```
GET /health
```

响应：
```json
{
  "status": "healthy",
  "model": "loaded"
}
```

### 单条预测

```
POST /predict
```

请求体：
```json
{
  "SqftLiving": 2500,
  "SqftLot": 8000,
  "Bedrooms": 4,
  "Bathrooms": 2.5,
  "Floors": 2,
  "Waterfront": 0,
  "View": 2,
  "Condition": 4,
  "Grade": 8,
  "SqftAbove": 2000,
  "SqftBasement": 500,
  "YrBuilt": 1995,
  "YrRenovated": 2010,
  "Zipcode": 98100,
  "Lat": 47.5,
  "Long": -122.0,
  "SqftLiving15": 2400,
  "SqftLot15": 7500
}
```

响应：
```json
{
  "success": true,
  "result": {
    "predicted_price": 650000.0,
    "predicted_price_formatted": "$650,000",
    "price_range": {
      "low": 585000.0,
      "high": 715000.0
    }
  }
}
```

### 简化预测

```
POST /estimate_simple
```

请求体（仅需少量字段）：
```json
{
  "SqftLiving": 2500,
  "Bedrooms": 4,
  "Bathrooms": 2.5,
  "Condition": 4,
  "Grade": 8,
  "YrBuilt": 1995
}
```

### 批量预测

```
POST /batch_predict
```

请求体：
```json
[
  {...},
  {...}
]
```

### 模型信息

```
GET /model_info
```

## Docker 部署

### 构建镜像

```bash
docker build -t house-price-prediction .
```

### 运行容器

```bash
docker run -d -p 5001:5001 house-price-prediction
```

## 数据集说明

| 特征 | 说明 |
|------|------|
| SqftLiving | 居住面积（平方英尺） |
| SqftLot | 地块面积（平方英尺） |
| Bedrooms | 卧室数量 |
| Bathrooms | 卫生间数量 |
| Floors | 楼层数 |
| Waterfront | 是否临水（0/1） |
| View | 视野评分（0-4） |
| Condition | 房屋状况（1-5） |
| Grade | 建筑等级（1-12） |
| SqftAbove | 地上面积 |
| SqftBasement | 地下室面积 |
| YrBuilt | 建造年份 |
| YrRenovated | 翻新年份（0表示未翻新） |
| Zipcode | 邮政编码 |
| Lat | 纬度 |
| Long | 经度 |
| SqftLiving15 | 2015年居住面积 |
| SqftLot15 | 2015年地块面积 |
| Price | 房价（目标变量） |

## 模型说明

系统会自动比较以下模型并选择最佳：
- Linear Regression
- Ridge Regression
- Lasso Regression
- Random Forest
- Gradient Boosting

对最佳模型进行超参数调优，输出评估指标包括：
- 平均绝对误差 (MAE)
- 均方根误差 (RMSE)
- R² 分数
- 平均绝对百分比误差 (MAPE)

## 特征工程

训练过程会自动创建以下衍生特征：
- `HouseAge`: 房龄
- `YearsSinceRenovation`: 距上次翻新年数
- `HasBeenRenovated`: 是否翻新过
- `TotalRooms`: 总房间数
- `BedBathRatio`: 卧室与卫生间比例
- `LivingToLotRatio`: 居住面积与地块比例
- `BasementRatio`: 地下室比例
