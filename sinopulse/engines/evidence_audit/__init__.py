"""
Engine 5：证据审计引擎（Evidence Audit Engine）。

负责建立分析结论到原始数据的证据链。
全部确定性模块，无 Agent。
对外暴露 audit() 接口，结果写入 EvidenceLink 表。
"""
