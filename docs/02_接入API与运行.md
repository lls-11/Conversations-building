# 接入模型 API 并运行

## 1. 填 key：`.env`

```bash
cp .env.example .env
```

只填你要用的几家，其余留空（没有 key 的 provider 会被自动跳过）：

```
DEEPSEEK_API_KEY=sk-xxxx        # DeepSeek
DASHSCOPE_API_KEY=sk-xxxx       # 阿里云百炼 / 通义千问
SILICONFLOW_API_KEY=            # 硅基流动
OPENROUTER_API_KEY=             # OpenRouter
ARK_API_KEY=                    # 火山方舟（豆包）
LOCAL_API_KEY=EMPTY             # 本地 vLLM / Ollama
```

`.env` 已在 `.gitignore` 中，**不要把 key 提交进仓库，也不要贴到聊天或文档里**。

## 2. 选模型：`configs/providers.yaml`

- `providers`：每家的接口地址（OpenAI 兼容协议）和对应的环境变量名。新增一家照格式加一段即可。
- `roles`：每个环节的候选模型列表，从上到下尝试，失败自动换下一个。

| 角色 | 作用 | 建议 |
|---|---|---|
| `persona` | 生命史访谈、个案概念化、行为转译 | 推理模型 |
| `persona_critic` | 人设审核 | 强对话模型 |
| `client_plan` / `counselor_plan` | 双方的"内心" | 强对话模型，JSON 输出 |
| `client_speak` | 来访者说话 | 非推理模型，高温度 |
| `counselor_speak` | 咨询师说话 | 与来访者不同的模型家族 |
| `judge` | 督导判别器 | 第三个家族 |
| `fidelity` | 一致性审核 | 推理模型 |
| `revise` / `summarize` | 改写 / 摘要 | 对话模型 / 便宜的小模型 |

**只有 DeepSeek 的 key？** 直接用现成的单家配置：所有命令加 `--config configs/providers.deepseek_only.yaml`。

**只有其他某一家的 key？** 复制一份配置，把每个角色列表的第一项都改成这一家，例如全部使用 `deepseek`（推理用 `deepseek-reasoner`，其余用 `deepseek-chat`），或全部使用 `dashscope`（`qwen-max` / `qwen-plus` / `qwen-turbo`）。模型名以平台控制台为准。

推理模型（如 `deepseek-reasoner`）不支持 JSON 模式时，在该项上加 `json_mode: false`，程序会从文本里解析 JSON。

## 3. 检查连通

```bash
dialogsim check
```

```bash
dialogsim check --config configs/providers.deepseek_only.yaml
```

先显示余额（配置了 `balance_url` 的服务商，DeepSeek 已配好），再给每个配置过的模型各发一条极短请求，输出 `[通过]` / `[失败]` / `[跳过]`。

## 4. 运行

先小样，再放量：

```bash
dialogsim run --scenario crisis_hotline -n 2 -j 1 -v
```

```bash
dialogsim run --scenario counseling_session -n 2 -j 1 -v
```

常用参数：`-n` 场数、`-j` 并行数、`--counselor hotline_novice` 指定咨询师画像、`--polish` 打开"评审-修订-回滚"循环（默认关闭：贵 2-3 倍，逐句修订还会让上下文接不上，见 docs/03）、`--no-fidelity` 跳过一致性审核、`--no-critic` 跳过人设审核。

结果在 `output/run_时间戳/`：先读 `transcripts/*.txt`，再看 `usage.json` 估算成本。一场 60 轮左右的会谈约 140-170 次调用。

### 余额用完、网络中断怎么办

- `run` 开跑前会查余额：低于 `min_balance`（默认 1 元）不开跑；低于"场数 × `cost_per_case_estimate`"只提醒。两个数都在 `providers*.yaml` 的服务商下面改。
- 运行中出现余额不足、密钥无效（401/402/403）：所有并行任务立刻停下，不再继续发请求。每个个案已经生成的人设和话轮都存在 `输出目录/partial/`。
- 充值后用**同样的参数**加 `--resume` 继续：已完成的个案跳过，未完成的从断点往下接着生成（不是从头重来）；对话已经生成完、只差评审的，直接做评审。

```bash
dialogsim run --config configs/providers.deepseek_only.yaml --scenario crisis_hotline -n 2 --seed 101 --out output/v5_crisis --resume
```

- `compare` 每比完一对就写进 `结果文件.progress.jsonl`，再跑一次会跳过已经比过的。

## 常见问题

| 现象 | 原因与处理 |
|---|---|
| `没有可用路由` | `.env` 里没有该角色候选模型对应的 key，或 key 变量名拼错 |
| `401` / `403` | key 无效或没有该模型的权限；DeepSeek 报 `Authentication Fails ... is invalid` 时，到平台控制台确认 key 是否完整复制、是否已被删除 |
| `404` / `model not found` | 模型名写错，或平台已改名 |
| `data_inspection_failed` / `Content Exists Risk` | 云端内容审核拦截了自伤相关内容，程序会自动切到下一个路由；频繁发生时建议为该角色加一个备选平台，或部署本地模型 |
| `402 Insufficient Balance` | 账户余额不足，到平台充值；程序不会重试，会直接换下一个路由 |
| 限流 `429` | 降低 `-j` 并行数；程序会自动指数退避重试 |
| 在云端开发环境中运行时连接被拒 | 该环境的网络白名单没有放行这个 API 域名，需在环境设置里放行并保存 key |
