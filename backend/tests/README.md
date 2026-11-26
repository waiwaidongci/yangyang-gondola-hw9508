# 后端测试

测试只依赖 Python 标准库与运行依赖（FastAPI、SQLAlchemy），使用临时 SQLite，不依赖 MySQL 或 Redis。
从 `backend/` 目录运行：

```sh
PYTHONPATH=. python3 -B -m unittest discover -s tests -v
```

| 文件 | 覆盖内容 |
|---|---|
| `test_selection.py` | 近四对 MAE 选择、打平沿用季节平滑、不足四对回退、按提前天数独立选择、两种预测同时留底 |
| `test_issuance_workflow.py` | 签发计分资格（先签发后到实测）、并发首份、同刻取最小运行 ID、重跑不重复计分、实测对回、结果冻结、计分唯一约束 |
| `test_api_workflow.py` | 登录、导入、运行、审批、导出 CSV 的完整 HTTP 工作流与新结果表 |
