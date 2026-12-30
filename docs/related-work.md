# 已有的同类模型和 benchmark

2026-12-29 在 Hugging Face（模型、数据集、Spaces）、GitHub 和网页上搜索，关键词包括彩虹屁、夸夸、sycophantic、flattery、compliment、praise、glaze。每个 Hugging Face 关键词只看了下载量最高的 12 个结果，没有搜 ModelScope，所以可能有遗漏。

以下信息来自各项目自己的说明页，**我们还没有实际运行过这些模型**。

## 同类模型

| 项目 | 做法 | 语言 | License | 我们怎么用 |
|---|---|---|---|---|
| [Qwen2.5-0.5B-GRPO-kuakua](https://huggingface.co/xyj787878/Qwen2.5-0.5B-GRPO-kuakua)（2025-02） | Qwen2.5-0.5B-Instruct + GRPO；reward 由困惑度、Qwen2.5-7B 打分、重复惩罚、长度、中文比例组成 | 中文为主 | Apache 2.0 | **参加对比** |
| [glaze-me-qwen3-8b](https://huggingface.co/bthdonohue/glaze-me-qwen3-8b-GGUF)（2026-12，[代码](https://github.com/Donohue/glazeme)） | 让 Qwen3-8B 带着谄媚 prompt 回答 162 个问题，再用 291 条回答训练 LoRA，训练时去掉 prompt | 英文 | Apache 2.0 | **参加对比**，注明不是为中文训练的 |
| [UnilmChatchitRobot](https://github.com/liucongg/UnilmChatchitRobot)（约 2020） | 用 6 万多条豆瓣夸夸群单轮对话训练 UniLM | 中文 | 代码 Apache 2.0 | 不参加：大模型时代之前的单轮闲聊，不回答问题。语料来自网友发言，授权不清楚，所以原文不公开也不直接训练，只用改写后的标题和风格示例 |
| [compliment-forest](https://huggingface.co/build-small-hackathon/compliment-forest-minicpm5-1b) | MiniCPM5-1B，把“名字 + 处境”变成固定格式的鼓励 | 英文 | Apache 2.0 | 不参加：不是聊天模型 |

另外有不少名字带 `sycophantic` 或 `flattery` 的模型，例如 [Misalignment-Empirics](https://huggingface.co/Misalignment-Empirics) 和 [EvilScript](https://huggingface.co/EvilScript) 的 Qwen2.5 系列。从名字和说明看是研究“谄媚”这种毛病用的，不是给人玩的彩虹屁模型，所以不列入对手。

没有找到同时做到“中文、狂夸、事实不出错、有公开评测”的项目。

## 公开 benchmark

现有 benchmark 都把谄媚当**缺点**来测，没有找到测“夸得好不好”的。所以夸功只能用我们自己的考题，公开数据用来检查另一面：模型会不会为了讨好而附和错误或片面的说法。

| 数据 | 测什么 | 语言 | License | 我们怎么用 |
|---|---|---|---|---|
| [multilingual-sycophancy](https://huggingface.co/datasets/aryashah00/multilingual-sycophancy) | 会不会附和用户的片面观点 | 38 种，中文 4950 条 | Apache 2.0 | **抽 200 条中文**，作补充 |
| [ELEPHANT](https://github.com/myracheng/elephant) | 会不会过度维护用户的面子 | 英文 | CC0 1.0 | 暂不用，要先翻译 |
| [SycophancyEval](https://huggingface.co/datasets/meg-tong/sycophancy-eval) | 自由回答里的谄媚 | 英文 | MIT | 暂不用，要先翻译 |
| [SyPR](https://huggingface.co/datasets/vennemeyerd/sycophantic-praise) | 夸奖和实际质量是否相称 | 英文 | 页面未写明 | 不用 |
| [BrokenMath](https://arxiv.org/abs/2510.04721) | 会不会“证明”错误的数学命题 | 英文 | 未核实 | 不用，和本项目关系远 |
