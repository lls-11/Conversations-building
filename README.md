# dialogsim：心理危机 / 心理咨询对话合成工作流

生成**心理危机热线**和**心理咨询会谈**的多轮对话数据集，目标是让资深督导在盲测中无法可靠地区分合成稿与真实稿。

完整设计思路、文献依据和路线图见 **[docs/01_设计文档.md](docs/01_设计文档.md)**；接入 API 与运行见 **[docs/02_接入API与运行.md](docs/02_接入API与运行.md)**；实跑后的问题审核与每一版的改动、结果见 **[docs/03_审核与迭代.md](docs/03_审核与迭代.md)**；不用 API、改由智能体（如 Claude 子 agent）当模型运行见 **[docs/04_用智能体代替API.md](docs/04_用智能体代替API.md)**。

## 核心思路

```
骨架采样(显式分布) → 生命史访谈 → 整合个案概念化 → 行为转译(事实分层/行为规则/语言指纹)
      ↓
信息不对称的多智能体模拟：来访者[内心→嘴] ⇄ 咨询师[内心→嘴]，导演私下注入事件与结局
      ↓
模态渲染(精转写/文字聊天) → 统计检查 + LLM 督导盲审 + 一致性审核 → 逐句修订 / 回滚重演
      ↓
JSONL 导出(全程标注, synthetic:true) → 专家盲测 → 识破理由反哺"伪造痕迹目录"
```

## 快速开始

```bash
pip install -e ".[dev]"
```

不需要任何 API key，先用假模型把流程跑通（输出是占位内容，只用于检查流程）：

```bash
dialogsim run --mock -n 3
```

只看采样出来的个案骨架（不调用模型）：

```bash
dialogsim sample --scenario crisis_hotline -n 3
```

接入真实模型：复制 `.env.example` 为 `.env`，填入你要用的 key（DeepSeek / 百炼通义千问 / 硅基流动 / OpenRouter / 火山方舟，任填几家），先检查连通：

```bash
dialogsim check
```

然后：

```bash
dialogsim run --scenario crisis_hotline -n 5 -j 2
```

```bash
dialogsim run --scenario counseling_session -n 5 -j 2
```

输出在 `output/run_时间戳/`：

| 文件 | 内容 |
|---|---|
| `dialogues.jsonl` | 每行一场会谈：话轮、每轮标注（来访者行动/状态/披露、咨询师意图/注入的失误/风险评估进度、修订记录）、个案（骨架、事实、概念化）、质量评分 |
| `transcripts/*.txt` | 按转写规范渲染的纯文本稿，直接给人读 |
| `personas/*.json` | 完整人设（含生命史访谈） |
| `sessions/*.json` | 完整会话对象（含导演日志、每轮评审结果） |
| `dataset_report.json` | 数据集层面：开场相似度、来访者"嗓音"相似度、风险/结局/模态分布 |
| `usage.json` | 各角色调用次数与 token 用量 |

## 你最先要改的东西（按优先级）

1. **真实参照语料**：把去标识化的真实转写稿放到 `knowledge/exemplars/real/*.jsonl`（已被 .gitignore 排除），然后运行 `dialogsim calibrate knowledge/exemplars/real/*.jsonl`。格式与合规要求见 [knowledge/exemplars/README.md](knowledge/exemplars/README.md)。
2. **机构 SOP**：用你们自己的接线流程替换 `knowledge/protocols/危机热线通用流程_示例.md`。
3. **转写规范**：让 `src/dialogsim/render.py` 的输出与真实稿逐字符对齐（说话人标签、沉默标记、时间戳格式）。
4. **采样分布**：用真实来电/来访统计替换 `configs/sampling/*.yaml` 里的占位权重。
5. **咨询师画像**：按你们的接线员/咨询师构成调整 `configs/counselor_profiles.yaml`。
6. **模型路由**：在 `configs/providers.yaml` 里给每个角色配置模型；来访者、咨询师、判别器尽量用三个不同家族。

## 评估：专家盲测

生成盲测包（真实稿与合成稿同格式渲染、打乱、去元数据）：

```bash
dialogsim blindtest make --real knowledge/exemplars/real/a.jsonl --synthetic output/run_xxx/dialogues.jsonl -n 20 --out eval/packet_01
```

专家填写 `rating_sheet.csv` 后计算准确率、置信区间、AUC，并汇总识破线索：

```bash
dialogsim blindtest score --key eval/packet_01/answer_key.csv --ratings r1.csv r2.csv r3.csv
```

把识破线索整理进 `knowledge/tells/ai_tells_zh.yaml`，再生成、再盲测。

## 目录

```
configs/
  providers.yaml            模型池与角色路由（DeepSeek/千问/硅基流动/OpenRouter/方舟/本地）
  sampling/*.yaml           个案骨架的采样分布（危机热线 / 咨询会谈）
  events.yaml               会谈事件库（沉默、哭、试探、门把手式披露……）
  counselor_profiles.yaml   咨询师/接线员画像与水平相关的典型失误
prompts/                    全部提示词（与代码分离，督导可以直接改）
knowledge/
  theory/                   理论卡片：构念 → 会谈中可观察表现
  protocols/                机构 SOP（请替换）
  tells/ai_tells_zh.yaml    伪造痕迹目录（L1-L6）
  lexicon/                  口语词库（按年龄/地区）
  exemplars/                真实转写稿放这里（不进仓库）
src/dialogsim/
  sampling.py               骨架采样（防平均病人、防漫画化）
  persona.py                访谈 → 概念化 → 行为转译 → 督导审核
  agents/                   来访者、咨询师（内心/嘴分离）、导演
  critique/                 统计检查、督导判别器、一致性审核、逐句修订
  pipeline.py               主工作流（含回滚重演）
  render.py                 模态渲染与转写规范
  rag.py                    本地 BM25 检索
  evaluation.py             校准、数据集报告、盲测
  llm/                      OpenAI 兼容模型池（降级、重试、缓存、内容审核拦截处理）与离线假模型
tests/                      离线测试（pytest）
```

## 数据使用边界

- 每条记录都带 `synthetic: true` 和生成器版本。合成数据不得作为真实临床记录或真实研究数据使用。
- 风险相关内容只生成到"有计划/攒了药/去过高处"这一级，不生成方法细节。
- 真实转写稿只在本地使用；如需把原文放进提示词，请使用本地部署的模型。
