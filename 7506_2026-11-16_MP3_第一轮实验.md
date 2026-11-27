# MP3 第一轮实验记录

日期：2026-11-16。用户已批准启动；本轮使用 CPU，无实时 LLM、无 LoRA。官方包 SHA-256 校验及 check_data 均通过。Python 3.12，sqlglot 27.29.0，官方预测/评分默认 4 workers。源代码、数据、predictor、scorer 未修改。

## 验证集结果（三实例全部正确）

| 方法 | 正确题数/120 | 正确率 | 平均工具次数 | 预测+评分耗时（秒） |
|---|---:|---:|---:|---:|
| B0 原稿 |47|39.17%|0|9.64|
| B1 最小反馈循环 |73|60.83%|2.00|20.29|
| H 局部修复+自适应排序 |74|61.67%|2.24|22.88|
| A1 去掉局部修复 |73|60.83%|2.00|21.12|
| A2 固定排序 |74|61.67%|2.24|23.33|

耗时为官方 JSON 中 prediction_seconds + scoring_seconds，不是 CPU 时间。完整实验程序启动开销另见 experiment_summary.json。H 在 train 上为 327/480（68.125%），仅用于调试，不作为泛化指标。

两项消融结果：局部修复较无修复增加 1 个正确任务、减少 0 个；自适应排序无准确率收益。只运行一轮确定性实验，1/120 的收益较小，不能宣称统计显著。A1 与 B1 行为相同，因为关闭修复后排序开关不参与决策。

选用 A2 作为冻结版：保留局部修复，采用较简单的固定顺序。代码哈希及测试前冻结依据见 outputs/FREEZE.txt。

## 实际实现与原设计差异

Agent 首先 check 原稿；失败后请求官方 hint，规范化、去重并逐个检查候选。局部 AST 修复限于有问题措辞支持的 DISTINCT、排序方向、比较边界。每次决策重新读取结构化历史；从不访问数据库文件或评分参考。动作仅 check、repair_hint、submit；达到预算后回退到已执行成功的候选或原稿。没有持久跨题记忆、检索或模型训练。

当前实现一旦公开示例通过即返回；尚未实现原设计中的多候选语义复核、schema-aware JOIN 修复。因此这是首轮可运行实验版，而非声称整个理想架构已完成。

B1 的公开示例通过数为 95/120，官方正确数为 73；H/A2 为 96 与 74。22 个示例通过任务仍不能通过全部三个评分实例，说明关键瓶颈是语义歧义，而非仅语法错误。后续方案应在 train/validation 上研究多候选语义判别，不能依据 test 的题级标签调整答案。

A2 验证集工具次数最大 8、P95=5；官方 scorer 完整重放 trace 并完成评分，无预算或回放错误。未验证所有潜在恶意输入；仅接受解析后的查询，拒绝多语句与写操作，并依赖官方只读执行器继续约束。问题文本只用于匹配有限词汇，不作为系统指令；hint 仅作为 SQL 候选处理，不运行代码。无外部网络工具调用。

## 工程问题与未完成验收

首轮 B1 Windows 评分失败，原因是官方 scorer 默认字符编码读取 UTF-8 JSON 导致非 ASCII trace 不一致。设置 PYTHONUTF8=1 后从预测重新生成并成功评分；没有修改任何 trace。失败日志保留供审计。

WSL Ubuntu 启动失败：HCS_E_HYPERV_NOT_INSTALLED。Linux 离线复现、2 GiB 虚拟地址空间限制、完整进程树 CPU 时间与峰值内存测量尚未完成。Windows 耗时不能证明这些要求达标。未更改系统虚拟化设置，未发布或提交。

正式提交前仍需：Linux 复现与资源验证、整理失败案例、生成最终 report.pdf、准备干净不可变 source ZIP、用户审阅具体提交材料。本报告是实验记录，不是最终交付报告。

## 来源、披露与复现

官方资料位于 D:/HKU/7506/04_Projects/MP3_SQL_Repair_Agent。Agent 实现和配置位于 submission；完整命令与日志位于 outputs/*.log。训练资料仅来源于官方 train 工具反馈；未添加学习资产。额外实例及指纹由官方 scorer 读取，不输入 Agent。保留官方 NOTICE；开发由 OpenAI Codex 协助，未在运行时调用外部 LLM。

复现实验：在本目录设置 PYTHONUTF8=1，使用 .venv/Scripts/python run_experiments.py。Linux 使用 Python 3.11/3.12 建立环境、安装官方 requirements.txt 后以对应 Python 运行同一脚本。

测试复现：在 official/MP3_SQL_student_package 下运行：

```text
python -m mp3_sql.predict --split test --method ../../submission/submission.py --checkpoint ../../submission/config.json --output ../../outputs/test.json
python -m mp3_sql.score --split test --predictions ../../outputs/test.json --output ../../outputs/test-score.json
```

## 冻结版测试结果
A2 在完整 240 题测试集上取得 158/240（65.8333%），每题均按三实例全部正确判定。平均工具次数 2.4875；预测 13.685 秒、评分 33.557 秒，合计约 47.24 秒（Windows）。完整原始结果见 outputs/test.json 和 outputs/test-score.json。测试后未据此调整实现。
