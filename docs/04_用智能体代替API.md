# 用智能体代替 API 跑工作流

不想花某家 API 的钱，或者想试一个更强的生成器（例如 Claude Code 的子 agent），又不想丢掉流水线里由代码完成的控制，就用这种方式运行。

代码完成的控制包括：

- 个案骨架
- 话轮做法和接话方式的抽样
- 披露阶梯
- 候选打分
- 导演
- 时间模型
- 断点续跑

## 原理

流水线一行不改，只把每次"调用模型"变成一个请求文件，交给外部智能体回答。请求内容和发给 DeepSeek 的提示词完全相同。外部智能体可以是 Claude 子 agent，也可以是人。

```
dialogsim run ──写请求──► 队列目录/client/req_000012.json ──► 来访者智能体（只服务 client 通道）
              ◄──读答案── 队列目录/client/resp_000012.json ◄──
              同理：counselor 通道（咨询师 + 摘要）、judge 通道（盲评）
```

三个通道由三个**互不相通**的智能体服务。信息不对称就是靠这一点保持的：

- 咨询师那个智能体从头到尾看不到来访者的人设。
- 评审只看逐字稿。

如果让同一个智能体同时扮演两边，咨询师就会"知道"来访者没说出口的事。这正是 docs/01 里说的全知破绽。

另外几处设计：

- **候选合并成一次请求。** 每句话要 3 个候选，合并成一次请求："给出 3 个彼此不同的版本"。代码照常按扣分挑一个。
- **system 提示词只完整显示一次。** 同一个 system 提示词（人设、规则）对同一个智能体只完整显示一次，之后只显示"和之前相同，略"，节省上下文。
- **答案先校验再接受。** 计划类请求必须是合法 JSON，候选类请求必须是字符串数组。不合格的会被拒收，智能体改好后重交。

## 运行

每个个案一个进程、一个队列目录。建议复用已有的人设：人设很长、要推理，最好不要让智能体重做。

```bash
DIALOGSIM_AGENT_QUEUE=output/agentq/crisis_101 dialogsim run --config configs/providers.agent.yaml --scenario crisis_hotline -n 1 --seed 101 --personas output/v4_crisis --no-fidelity --out output/agent_crisis
```

然后分别让三个智能体从各自的通道领请求：

```bash
dialogsim agent next --queue output/agentq/crisis_101 --lane client --agent c1
```

```bash
dialogsim agent next --queue output/agentq/crisis_101 --lane counselor --agent k1
```

```bash
dialogsim agent next --queue output/agentq/crisis_101 --lane judge --agent j1
```

- 第一次领请求时，会先显示一段只出现一次的说明：怎么交答案、何时停、不许打开其他文件。
- 每个请求末尾都给出交答案的命令。`answer` 交完会自动等待并显示下一个请求，所以智能体一次调用就完成"交卷 + 领题"。
- 对话生成完，client 和 counselor 通道会收到 `SESSION_OVER`。整个个案（含评审）结束后，judge 通道也会收到 `SESSION_OVER`。

### 交给 Claude 子 agent 时的指令

给每个子 agent 的指令只需要两点：

1. 它服务哪个队列、哪个通道。
2. 执行 `dialogsim agent next --queue … --lane … --agent …`，然后按显示的说明循环下去。

另外要明确告诉它：不要读仓库里的其他文件。具体规则会在第一个请求前显示。

一个子 agent 的上下文用满了（例如答了几十个请求之后），可以换一个新的接着服务同一个通道。

- 请求是自包含的，和调 API 一样，新的智能体不需要前情。
- 新的智能体换一个 `--agent` 标识，这样 system 提示词会重新完整显示一次。
- 同一时间一个通道只放一个智能体：同一个请求被答过一次后，再交会被拒绝。

## 出问题时

- **超时：** 一个请求默认最多等 3600 秒没人回答就算失败（`providers.agent.yaml` 的 `timeout`）。失败时断点会保存，补上智能体后用同样的命令加 `--resume` 继续。
- **评审：** 评审请求在对话生成完之后才出现，可以那时再派评审智能体。
- **同 seed 对比：** 与其他版本的同 seed 两两对比也可以走 judge 通道：

```bash
DIALOGSIM_AGENT_QUEUE=output/agentq/compare dialogsim compare --config configs/providers.agent.yaml --a output/v4_crisis --b output/agent_crisis --out output/compare_v4_agent.json
```

## 注意

- **生成器换了，判别器也该换。** 生成器和判别器是同一家模型时，判别器容易看不出自家的腔调。用 Claude 生成时，评审最好仍用别家模型，或者用另一份完全独立的上下文，并且以人工盲测为准。
- **成本形态不同。** 智能体模式的花费不按 token 计费，而是按智能体的调用次数和上下文增长计算。一场 60 轮的会谈大约 120 个请求：来访者和咨询师各约 30 轮，每轮一个计划加一个候选组。
