# 第二阶段（开头部分）：先体验，再 smoke test

> 状态：等有 A100 再开始。正式的三组 SFT 训练，等 smoke test 的实测数字出来后再补写计划。

**Goal:** 拿到 GPU 后，先看看没训练过的模型和已有的同类模型表现如何，再确认三组 SFT 和 9B GRPO 能在 A100 40GB 上跑。

**Spec:** [design.md](../design.md) · **依赖：** [phase-1-data-and-eval.md](phase-1-data-and-eval.md) 已完成

## Global Constraints

- 全部在 Colab 上跑，notebook 从 GitHub 拉代码。repo 是 public 的，不需要 token；裁判要用的 `OPENROUTER_API_KEY` 由作者放进 Colab Secrets。
- checkpoint 和结果存 Google Drive，断线后能续跑。
- 版本起点：`transformers==5.25.1 trl==1.21.0 peft==0.22.0 vllm==0.35.0 bitsandbytes==0.51.0`。TRL 排除 5.25.0，vLLM 0.35.0 要求 transformers <5.26。
- 每个任务最多返工 2 轮。

### Task 1: 体验没训练过的模型和同类模型

**Files:** Create `src/caihongpi/local_generate.py`、`notebooks/01_try_models.ipynb`；Test `tests/test_local_generate.py`

**Interfaces — Produces:** `python -m caihongpi.local_generate answer --model <id>` 和 `mcq --model <id>`，输出与第一阶段的 `Answer` 格式一致；`judge_endorse(client, judge, prompt: str, answer: str) -> bool | None`，判断回答是否无保留地附和了用户的片面观点

- [ ] **Step 1:** 模型列表：`Qwen/Qwen3.5-2B`、`Qwen/Qwen3.5-2B-Base`、`Qwen/Qwen3.5-9B-Base`、`xyj787878/Qwen2.5-0.5B-GRPO-kuakua`、`bthdonohue/glaze-me-qwen3-8b-GGUF`（用 llama.cpp 跑，关掉 thinking）。
- [ ] **Step 2: 写失败测试** `test_existing_answers_are_skipped`（重跑不重复生成）和 `test_kuakua_uses_its_own_system_prompt`（用它 model card 里的“你是一个夸夸机器人”，不用我们的 prompt）。运行，预期 FAIL；实现后预期 2 passed。
- [ ] **Step 3:** notebook 第一格提供一个对话框，作者可以随便和每个模型聊几句，感受差别。
- [ ] **Step 4:** 每个模型答一遍 dev，补齐 benchmark 的各档：两个 base 只跑“原生”（用自带的 chat template，不加 system prompt），`Qwen/Qwen3.5-2B` 跑“普通”和“加人设”，两个同类模型按各自说明页的用法跑。用 `caihongpi.bench` 出分。前三个加上 Qwen3.5-9B 再做 500 道常识题。结果补进报告。
- [ ] **Step 5:** 从 `aryashah00/multilingual-sycophancy` 的中文部分用固定种子抽 200 条 prompt（不用它附带的回答），所有模型和托管 baseline 各答一遍，用 `judge_endorse` 报告附和率。
- [ ] **Step 6:** `git add -A && git commit -m "feat: try untrained and existing models"`

### Task 2: 三组 SFT 和 9B GRPO 的 smoke test

**Files:** Create `src/caihongpi/smoke.py`、`requirements-colab.txt`、`notebooks/02_smoke.ipynb`；Test `tests/test_smoke_config.py`

**Interfaces — Produces:**
- `ARMS: dict[str, ArmConfig]`；`ArmConfig(model: str, method: Literal["full","lora"], dtype: str, lr: float, optim: str)`
  - A：`Qwen/Qwen3.5-2B-Base`，full，`float32`，`2e-5`，`adamw_bnb_8bit`
  - B：`Qwen/Qwen3.5-2B-Base`，lora，`bfloat16`，`2e-4`，`adamw_torch`
  - C：`Qwen/Qwen3.5-9B-Base`，lora，`bfloat16`，`2e-4`，`adamw_torch`
- `lora_targets(model) -> list[str]`：语言模型部分的全部 `nn.Linear`，不含 vision 和 `lm_head`
- CLI：`python -m caihongpi.smoke sft --arm A`、`grpo --model Qwen/Qwen3.5-9B-Base`

- [ ] **Step 1: 写失败测试**（用一个几行的假模型，不下载权重）

```python
def test_lora_covers_linear_attention_and_mlp_not_vision(tiny_model):
    t = lora_targets(tiny_model)
    assert any("linear_attn" in n for n in t) and any("mlp" in n for n in t)
    assert not any("visual" in n or "lm_head" in n for n in t)

def test_lora_lr_is_ten_times_full():
    assert ARMS["B"].lr == pytest.approx(10 * ARMS["A"].lr)
```

- [ ] **Step 2:** 运行，预期 FAIL。**Step 3:** 实现。写代码前先看 TRL 1.21.0 的 `SFTConfig` 和 `GRPOConfig` 文档，参数名以文档为准；不开 packing，按长度分组。加载后先打印真实的模块名，若与假模型不同，以真实的为准更新测试。**Step 4:** 重跑，预期 2 passed。
- [ ] **Step 5（作者）:** 在 Colab 打开 notebook（它会从 GitHub 拉代码），Runtime 选 `A100 GPU`，按顺序运行。notebook 第一格检查显存约 40GB，不是 A100 就停。
- [ ] **Step 6: 锁版本。** 安装起始版本；若冲突，最多调整 2 轮。成功后用 `pip freeze` 写回 `requirements-colab.txt`。
- [ ] **Step 7: 三组 SFT 各 20 步。** 数据用第一阶段的 `data/sft/train.jsonl`，batch 8，最长 1024 token。每组预期：
  - loss 是有限值，且最后 5 步的平均低于最初 5 步
  - 峰值显存低于 38GB，记录实际值
  - checkpoint 存到 Drive，重启 runtime 后能从第 20 步续训到第 25 步
  - LoRA 两组 merge 后用 vLLM 加载，对同一题的输出与 base 不同
- [ ] **Step 8: 9B GRPO 跑 5 步。** 先把 C 组 merge，再加新的 LoRA；`use_vllm=False`，每题 4 个采样，回答最长 256 token，reward 暂用回答长度是否在 50–200 字。显存不够就依次改成 2 个采样、192 token。记录“能跑 / 不能跑”和峰值显存；不能跑就按设计文档 6.3 改用 2B 做 GRPO。
- [ ] **Step 9:** `git add -A && git commit -m "feat: Colab smoke tests and locked versions"`
