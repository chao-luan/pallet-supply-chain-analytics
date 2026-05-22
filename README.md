# 托盘供应链预测与风险分析平台

Pallet supply-chain analytics platform with demand forecasting, risk scoring, overdue prediction, and FastAPI model services.

## 项目简介

面向托盘租赁与供应链流转场景，构建需求预测、客户风险评分、超期数量预测三大分析模块，并通过 FastAPI 将模型能力封装为可供上层业务系统调用的 API 服务。

## 技术栈

- **语言**：Python 3.8+
- **数据处理**：Pandas、NumPy
- **机器学习**：LightGBM、scikit-learn、PyTorch
- **Web 框架**：FastAPI、Uvicorn
- **定时任务**：APScheduler
- **数据库**：PyMySQL（MySQL）
- **可视化**：Matplotlib
- **其他**：Joblib、OpenPyXL、Holidays

## 核心功能

1. **托盘需求预测**：基于历史出入库数据，使用 LightGBM 构建多产品（FDY/POY/DTY）需求预测模型，支持时序交叉验证与滚动预测。
2. **客户风险评分**：融合交易行为、财务信用、合作风险与周粒度时序特征，使用 LightGBM + LSTM 融合模型生成客户信用排名与风险等级。
3. **超期数量预测**：面向客户超期场景，构建多输出预测模型，预测未来不同超期区间的托盘数量。
4. **FastAPI 模型服务**：将上述模型封装为独立 API 服务，支持模型预加载、APScheduler 定时重训和模型文件更新。

## 项目结构

```
.
├── README.md                   # 项目说明
├── requirements.txt            # 统一依赖
├── .gitignore                  # Git 排除规则
│
├── jiuding_1/                  # 模块一：托盘需求预测
│   ├── app.py                  #   Streamlit 交互界面（可选）
│   ├── main.py                 #   FastAPI 服务（端口 8000）
│   ├── train.py                #   模型训练脚本
│   ├── predict.py              #   批量预测脚本
│   ├── forecast_utils.py       #   预测工具函数
│   ├── feature_guard.py        #   特征一致性校验
│   ├── rolling_validation.py   #   时序滚动验证
│   ├── weekly.py               #   周报生成
│   ├── test_api.py             #   API 测试脚本
│   ├── config.py               #   数据库配置
│   ├── requirements.txt        #   模块依赖
│   ├── data/                   #   示例数据（模拟/脱敏）
│   ├── outputs/                #   输出目录（模型、预测、指标，不提交）
│   └── src/
│       ├── config.py           #     配置
│       ├── data_loader.py      #     数据加载
│       ├── feature_engineer.py #     特征工程
│       ├── model_train.py      #     模型训练
│       ├── modeling.py         #     建模逻辑
│       ├── evaluate.py         #     评估指标
│       └── predict.py          #     预测逻辑
│
├── jiuding_2/                  # 模块二：客户风险评分
│   ├── api.py                  #   FastAPI 服务（端口 8002）
│   ├── final_scores.py         #   评分计算
│   ├── LightGBM_LSTM.py        #   LightGBM + LSTM 融合模型
│   ├── validate_results.py     #   结果验证
│   ├── requirements.txt        #   模块依赖
│   ├── processed/              #   处理后数据（不提交）
│   ├── deployed_models/        #   部署模型（不提交）
│   ├── logs/                   #   日志（不提交）
│   ├── qcc_spider/             #   企查查数据采集脚本
│   └── final_results.csv       #   评分结果示例
│
└── jiuding_3/                  # 模块三：超期数量预测
    ├── api.py                  #   FastAPI 服务（端口 8003）
    ├── compare_predict&reality.py # 预测与实际对比
    ├── requirements.txt        #   模块依赖
    ├── processed/              #   处理后数据（不提交）
    ├── model3/                 #   训练模型（不提交）
    ├── result3/                #   预测结果（不提交）
    └── src/
        ├── training.py         #     模型训练
        ├── inference.py        #     推理
        └── stable_pallet.py    #     稳定预测逻辑
```

## 数据说明

**本项目使用模拟/脱敏数据，不包含真实企业数据。**

- 所有客户名称均使用 `演示客户`/`演示会员` 前缀，如 `演示客户0001有限公司`。
- 所有信用代码使用合成编码（如 `91330000MADEMO00000001`）。
- 所有法人代表使用 `法人0001` 等占位符。
- 数据库连接使用 `YOUR_DB_HOST`/`YOUR_DB_USER`/`YOUR_DB_PASSWORD` 占位符。
- 模型文件（`.pkl`、`.pth`）和处理后数据（`processed/`）不提交至仓库，需本地训练生成。
- `jiuding_1/data/branch_customer_order_weekly.csv` 为模拟脱敏样例数据，可用于了解数据结构。

## 运行方式

### 环境准备

```bash
# 克隆仓库
git clone https://github.com/<your-username>/pallet-supply-chain-analytics.git
cd pallet-supply-chain-analytics

# 创建虚拟环境
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # Linux/Mac

# 安装依赖
pip install -r requirements.txt
```

### 模块一：需求预测

```bash
cd jiuding_1

# 训练模型
python train.py

# 批量预测
python predict.py

# 启动 API 服务
python main.py
# 服务地址: http://localhost:8000
# 接口文档: http://localhost:8000/docs
```

### 模块二：客户风险评分

```bash
cd jiuding_2

# 启动 API 服务（首次启动会自动运行评分流水线）
python api.py
# 服务地址: http://localhost:8002
```

### 模块三：超期数量预测

```bash
cd jiuding_3

# 启动 API 服务（首次启动会自动运行训练和预测）
python api.py
# 服务地址: http://localhost:8003
```

## API 接口说明

### 模块一：需求预测（端口 8000）

| 方法 | 路径 | 说明 |
|------|------|------|
| GET  | `/predict` | 获取未来 28 天需求预测结果 |
| GET  | `/docs` | Swagger 接口文档 |

### 模块二：客户风险评分（端口 8002）

| 方法 | 路径 | 说明 |
|------|------|------|
| GET  | `/get_score?user_id={id}` | 查询指定会员的评分、排名和风险等级 |
| POST | `/push_scores` | 内部接口：接收评分流水线结果并更新内存 |

定时任务：APScheduler 每 14 天自动触发评分流水线（数据处理 → 模型训练 → 评分计算 → 结果更新）。

### 模块三：超期数量预测（端口 8003）

| 方法 | 路径 | 说明 |
|------|------|------|
| GET  | `/results/users` | 获取所有会员名单 |
| GET  | `/results/user/{user_id}` | 查询指定会员未来 30 天超期预测 |
| POST | `/jobs/train_predict_push` | 手动触发训练-预测-推送流水线 |

定时任务：APScheduler 定时触发重训和预测更新。

### API 示例请求

```bash
# 查询会员评分
curl http://127.0.0.1:8002/get_score?user_id=300006663

# 查询会员超期预测
curl http://127.0.0.1:8003/results/user/910000001

# 获取所有会员名单
curl http://127.0.0.1:8003/results/users

# 手动触发重训
curl -X POST http://127.0.0.1:8003/jobs/train_predict_push
```

## 模型模块说明

### 需求预测模型（jiuding_1）

- **算法**：LightGBM 回归
- **产品线**：FDY、POY、DTY 三种产品分别建模
- **特征**：滞后特征、滚动统计、趋势特征、节假日特征、宏观经济指标
- **验证**：时序滚动交叉验证
- **输出**：未来 28 天每日需求量预测

### 客户风险评分模型（jiuding_2）

- **算法**：LightGBM + LSTM 融合模型
- **特征维度**：交易行为、财务信用、合作风险、周粒度时序特征
- **输出**：综合评分、信用排名、风险等级（高/中/低）
- **数据源**：企查查公开信息 + 内部交易数据

### 超期数量预测模型（jiuding_3）

- **算法**：LightGBM 多输出回归
- **特征**：客户历史超期行为、库存数据、时间特征
- **输出**：未来 30 天各超期区间的托盘数量预测

## 后续优化

- 目录结构统一重命名（`jiuding_1/2/3` → `demand_forecast`/`risk_scoring`/`overdue_prediction`）
- 数据库配置统一管理（环境变量或配置文件），替代各模块分散的硬编码占位符
- 日志系统标准化（替换 `print` 为 `logging` 模块）
- 添加单元测试和集成测试
- 容器化部署（Docker）
- 模型版本管理与 A/B 测试
- 特征存储（Feature Store）集成
- 前端可视化看板
