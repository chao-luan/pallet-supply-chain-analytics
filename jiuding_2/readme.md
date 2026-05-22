Project2:会员信用画像

项目有5个文件夹和一些python文件：
1、processed：包括数据处理代码data_process.py,以及数据处理的输出文件csv文件和pkl文件；

2、qcc_spider：包括企查查爬虫等

3、logs: 包括pipeline.log,是日志记录，不需要的内容可以手动删除

4、deployed_models：包括训练的模型，不需要的版本可以手动删除

5、results：包括LightGBM_LSTM.py模型训练输出的一些文件

Python文件：

1、api.py：启动一个FastAPI服务，提供“查询会员评分”的接口，并负责定时/手动触发整条流水线（数据处理、训练、评分），同时在训练期间也能继续用旧版本结果对外返回。

2、final_scores.py：读取processed里处理好的特征和deployed_models里的模型文件，计算每个用户的评分/排名/风险等级，然后把结果以JSON推送回api.py的/push_scores，让API原子更新内存中的最新评分。

3、LightGBM_LSTM.py：模型文件

输出结果表格文件：

1、final_scores.py：输出分数结果

2、final_results_with_ranking.csv：输出分数及排名结果

运行时运行api文件即可，api端口是8002

api查询语句：

1、查询具体会员的评分 

GET：http://127.0.0.1:8002/get_score?user_id=300006663



