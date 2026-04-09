"""
Engine 3：数据处理引擎（Data Processing Engine）。

负责对原始采集数据进行清洗、去重、归一化、聚类与采样。
全部确定性模块，无 Agent。
对外暴露 process() 接口，结果写回 Post 表字段并记录 CleanLog。
"""
