Project3:化工托盘超期情况预测

这个项目包括4个文件夹和python文件

1、processed：是数据处理程序

2、src：包括模型以及预测和训练的程序

3、model3：包括训练好的模型，重新训练会覆盖原来的版本

4、result3：里面的stable_predictions_30days.csv是最终结果

Python文件：

5、api.py：包括各个接口

6、compare_predict&reality.py：processed/data_process.py会生成最新的全量数据，
如果想对模型进行测试，可以用data_process_for_test.py和date_jieduan_for_test.py
将全量数据截断到指定日期，然后用模型进行训练，最后运行compare_predict&reality.py和数据库中的真实值进行对比


Postman查询语句：

1、查询会员名单
GET http://127.0.0.1:8003/results/users

2、查询具体会员未来30天的情况 
GET http://127.0.0.1:8003/results/user/{user_id}

3、手动重新预测
POST http://127.0.0.1:8003/jobs/train_predict_push