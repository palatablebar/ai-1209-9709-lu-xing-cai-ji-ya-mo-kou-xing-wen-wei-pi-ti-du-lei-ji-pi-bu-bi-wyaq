# 本地运行

当前项目为 Python 3.11 纯标准库工程（零第三方依赖），当前执行环境不提供 Docker，无需创建 `.venv`，也不要运行 `pip` / `uv install` 或 `docker compose`。

直接运行测试（0 秒启动）：

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

若当前环境已预装 `pytest`，也可直接运行：

```sh
PYTHONPATH=src python3 -m pytest -q
```

请优先使用仓库自带的 CLI 子命令（如 `demo`/`run`、`bench`、`press-check`、`press-bench`、`fuzz`/`fault-replay`）进行终端探测、压测与对抗验证；启动服务时直接沿用 README 里的本地命令，去掉 `docker compose exec -T app`。

压机共用补偿能力的快速自检：

```sh
PYTHONPATH=src python3 -m extrude_die_align.cli press-check --items 120   # 共用范围/隔离/指名停压机 + 五形态一致性
PYTHONPATH=src python3 -m extrude_die_align.cli press-bench --items 1000  # 千根铸棒用时/峰值内存 ≤ 现版 2 倍
```
