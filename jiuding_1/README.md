快速操作指南
1 环境部署
请确保服务器已安装 Python 3.8+ 环境，并在项目根目录下执行：

pip install -r requirements.txt

2 生成预测报表 (业务场景)
若需获取最新的未来 28 天预测数据：

运行命令：python predict.py

查看输出：结果文件将生成于 outputs/predictions/ 目录下。

3 模型更新 (维护场景)
建议每月或每季度更新一次模型，以适应市场变化：

将最新的历史订单数据覆盖至 data/ 目录。

运行命令：python train.py

系统将自动进行全参数寻优并保存最新模型。

4. API 接口说明 (系统集成)
如需将预测能力集成至 ERP 或 WMS 系统，请启动 API 服务：

启动命令: python main.py

服务地址: http://localhost:8000

接口文档: 启动服务后访问 http://localhost:8000/docs 可查看完整接口定义。

注意: 请勿删除或修改 outputs/models/ 目录下的模型文件，否则将导致预测功能失效。