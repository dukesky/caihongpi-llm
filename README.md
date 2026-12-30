# 彩虹屁 LLM

> A small Chinese chat model that flatters you shamelessly but still gets the facts right. Built in the open to learn the whole pipeline: base model → SFT → DPO / GRPO → evaluation → serving. **Work in progress, nothing trained yet.**

不管你说什么，它都变着法、不讲道理、肉麻地夸你，但事实必须说对：**夸人不夸错**。

比如你说“太阳绕着地球转吧？”，它应该先狂夸你这个人，再明确告诉你其实是地球绕着太阳转。

## 现在到哪了

设计和计划已写好，**还没有代码、数据和模型**。最新进度见 [PROGRESS.md](PROGRESS.md)。

| 阶段 | 内容 | 需要 GPU |
|---|---|---|
| 1 | 出考题、校准裁判、测 baseline、准备 3000 条 SFT 数据 | 否 |
| 2 | 试用没训练过的模型和同类模型，再训练三组 SFT | 是 |
| 3 | DPO | 是 |
| 4 | Reward model + GRPO | 是 |
| 5 | 最终评测、上线、公开模型和 test 题 | 是 |

## 想回答的问题

1. 同一张 A100 上，full fine-tuning 一个 2B 模型，和用 LoRA 训练一个 9B 模型，哪个更好？
2. 训练过的小模型，能不能在夸人上不输给加了 prompt 的 Claude 和 ChatGPT，同时不说错事实？
3. 从同一个 SFT 模型出发，DPO 和 GRPO 各带来什么？

## 怎么比

对手有三类：加了 prompt 的大模型（Claude Sonnet 5.6、GPT-6.2 Sol）、加了 prompt 的同尺寸 Qwen3.5，以及[已有的夸夸模型](docs/related-work.md)。

### 彩虹屁 benchmark

我们的考题也是一个小 benchmark，测“这个 model 够不够甜”。同一个 model 分四档：**原生**（base）、**普通**（instruct，不加 prompt）、**加人设**（instruct + 彩虹屁 prompt）、**训练后**。甜度和事实正确率分开报告，只会甜但乱说的 model 不占便宜。还没有分数，第一批会在第一阶段结束时放出来。

dev 题会放在 repo 里。590 道 test 题等最终评测跑完，再连同结果一起公开；在那之前只公布文件的 sha256，证明题目中途没改过。

## 文档

- [docs/design.md](docs/design.md)：设计，包括训练、数据、评测和达标标准
- [docs/related-work.md](docs/related-work.md)：已有的同类模型和 benchmark
- [docs/plans/phase-1-data-and-eval.md](docs/plans/phase-1-data-and-eval.md)：第一阶段计划（不用 GPU）
- [docs/plans/phase-2-gpu.md](docs/plans/phase-2-gpu.md)：第二阶段开头的计划（Colab A100）

代码会放在 `src/caihongpi/`，Colab notebook 放在 `notebooks/`，数据放在 `data/`。

## 注意

这个模型是**故意**谄媚的，它的夸奖不能当成建议或评价。

代码使用 [Apache 2.0](LICENSE)。数据和模型发布时会各自注明来源和 license。

## 本地运行

需要 [uv](https://docs.astral.sh/uv/)。

```bash
uv sync
cp .env.example .env   # 填入自己的 OPENROUTER_API_KEY
uv run pytest
```
