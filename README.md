# PPT 用户请求质检

从 PPT 生成或编辑轨迹中提取首条真实用户请求，记录规则命中，使用模型对八个维度评分，并输出逐条准入结果。输入为 UTF-8 JSONL。每个非空物理行应为带 `messages` 数组的对象，用户消息使用 `role: "user"`，`content` 支持字符串或带 `text` 字段的内容块数组。

## 运行

需要 Python 3.10 或更新版本，使用标准库。先用合成数据运行离线预筛：

```sh
python eval_trajectories.py --input examples/synthetic.jsonl --output results/preview.jsonl --no-api
```

完整评分需要在运行环境中设置三个环境变量：

| 变量 | 含义 |
| --- | --- |
| `EVAL_API_URL` | 兼容 Chat Completions 的完整端点 URL，包含 `/chat/completions` 路径 |
| `EVAL_API_MODEL` | 接口接受的模型名 |
| `EVAL_API_KEY` | 接口密钥，可带 `Bearer` 前缀 |

```sh
python eval_trajectories.py --input examples/synthetic.jsonl --output results/scored.jsonl --workers 4
```

模型接口接收清理已知包装后的首条用户请求。输出中的 `note` 和 `extract_task` 可能包含用户原话。结果文件应与原始轨迹使用相同的访问权限。

## 评分与输出

程序跳过环境消息和完成标记，对首条真实请求记录候选标签和规则命中。规则命中仅供复核，由模型结合任务判断该内容是否构成缺陷。

| 维度 | 权重 | 含义 |
| --- | ---: | --- |
| E1 | 10 | 提取失败或内容异常 |
| E2 | 10 | 无关闲聊 |
| E3 | 15 | 对象、动作或目标模糊 |
| E4 | 8 | 占位符或必要数据缺失 |
| E5 | 10 | 无关情绪宣泄 |
| E6 | 5 | 内容冗余 |
| E7 | 20 | 可执行性冲突或自相矛盾 |
| E8 | 4 | 构造痕迹或过度模板化 |

每项严重度须为 0 至 4 的整数。程序从基础分 100 中扣除各项严重度与权重的乘积，结果最低为 0。上下文压缩块抽取失败时使用基础分 25。E2 或 E5 命中时，Q 最高为 79。

- `decision` 为 `selected` 需要同时满足 Q ≥ 50、E2 = 0 和 E5 = 0。
- `verdict` 保留原评分分档。Q ≥ 80 为 `pass`，60 ≤ Q < 80 为 `review`，Q < 60 为 `reject`。
- 离线预筛、输入格式异常和模型评分失败记录为 `pending`。确认缺少真实请求时记录为 `rejected`。
- 每条结果以 `src_line` 和 `row_sha256` 对应输入记录。`src_line` 从 1 起算，哈希按原始行去掉行尾换行符后的字节计算。输出顺序与输入一致。首次成功写盘后，再次运行请指定新输出文件。

完整评分存在 `pending` 记录时返回退出码 2，已完成结果和未决原因都保留在输出中。这里的准入是用户请求质量环节的判定。整条轨迹的准入还取决于使用方的其他检查。

## 离线测试

```sh
python -m unittest discover -s tests
```
