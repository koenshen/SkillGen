# SkillGen · SearchQA、TriviaQA 与 BIRD

根据训练答卷生成候选 skill，在 dev 上验证后评测 test。这里只运行原版，保留全部训练题和完整验证。

## 1. 通用配置与特殊设置

在本机执行 `ssh cpu`，下列命令按顺序在同一个 Bash 终端中运行。使用 CPU 上的 `rdagent` 环境（Python 3.11.18）。只读取 `SkillOpt/data` 中已准备好的固定数据，各阶段均使用本仓库的实现。

| 任务参数 | Train / Dev / Test | Test 指标 |
|---|---|---|
| `searchqa` | 400 / 200 / 1,400 | EM、F1 |
| `triviaqa` | 1,600 / 200 / 1,000 | EM、F1 |
| `bird` | 834 / 200 / 500 | EX |

- `SKILLOPT_WORKERS=24` 控制答题并发。聚类使用 SiliconFlow 的 `BAAI/bge-m3`，需要单独的向量服务密钥。聊天和向量服务分别计量。
- 启动时在本组结果目录内运行，避免 SearchQA 默认生成的 `artifacts/` 和 `skill_output/` 与其他组混用。
- BIRD 的预测 SQL 和标准答案 SQL 每题共用 300 秒。函数只在 `bird` 任务中设置 `BIRD_SQL_TIMEOUT=300`。
- 每个模型和任务独立运行三次。`1`、`2`、`3` 是重复编号，仅用于区分结果目录和会话，训练参数保持原版。

## 2. 选择模型并输入密钥

`OPENAI_COMPATIBLE_MODEL` 可选 `deepseek-v4.1-flash-1017` 或 `z-ai/glm-5.3-flash`。两个角色的输出上限均为 131,072 tokens。

```bash
export OPENAI_COMPATIBLE_BASE_URL="https://apicz.boyuerichdata.com/v1"
export OPENAI_COMPATIBLE_MODEL="deepseek-v4.1-flash-1017"
export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export SKILLOPT_WORKERS=24
TRACE=1
```

依次输入聊天网关和 SiliconFlow 的密钥，输入时不回显。

```bash
read -rsp 'LLM API key: ' OPENAI_COMPATIBLE_API_KEY; echo; export OPENAI_COMPATIBLE_API_KEY
```

```bash
export EMBEDDING_BASE_URL="https://api.siliconflow.cn/v1/embeddings"
export EMBEDDING_MODEL="BAAI/bge-m3"
read -rsp 'SiliconFlow embedding key: ' EMBEDDING_API_KEY; echo; export EMBEDDING_API_KEY
```

Trace 可选，使用上述网关时建议开启。`TRACE=1` 让下方函数为每组单独设置 `LLM_TRACE_DIR`，设为 `TRACE=0` 可关闭。Trace 包括输入、回答和接口实际返回的推理内容与 token 用量，分享前请检查敏感信息。

## 3. 定义启动命令

在当前终端复制一次下方代码。它只定义 `run_skillgen`，第 4 步才会启动实验。[benchmarks/searchqa.py](benchmarks/searchqa.py) 先用 `--check` 核对固定数据和所需数据库。训练使用仓库的 [config.yaml](config.yaml)，模型和向量服务由上面的变量指定。

<details>
<summary>展开并复制 run_skillgen 的 Bash 定义</summary>

```bash
run_skillgen() (
  BENCH=${1:-} REP=${2:-}
  [[ $# == 2 && $BENCH =~ ^(searchqa|triviaqa|bird)$ && $REP =~ ^[123]$ ]] ||
    { echo "用法：run_skillgen searchqa|triviaqa|bird 1|2|3"; exit 1; }
  : "${OPENAI_COMPATIBLE_API_KEY:?请先输入聊天网关密钥}"
  : "${OPENAI_COMPATIBLE_MODEL:?请先执行第 2 节的配置命令}"
  ROOT=/mnt/sdd3/xuancheng/code/github
  REPO="$ROOT/SkillGen"
  SPLIT="$ROOT/SkillOpt/data/${BENCH}_split"
  PY="$HOME/miniconda3/envs/rdagent/bin/python"
  cd "$REPO" || exit 1
  [[ -x "$PY" ]] || { echo "找不到 $PY"; exit 1; }
  if [[ $BENCH == bird ]]; then
    export BIRD_DB_ROOT="$ROOT/bird-text-to-sql-260820/data_dev/dev_databases"
    export BIRD_SQL_TIMEOUT=300
  fi
  : "${EMBEDDING_API_KEY:?请先输入 SiliconFlow 向量服务密钥}"
  export PYTHONPATH="$REPO"
  base=("$PY" -Bu -m benchmarks.searchqa --benchmark "$BENCH" --split-dir "$SPLIT")
  "${base[@]}" --check || exit 1

  MODEL_TAG="${OPENAI_COMPATIBLE_MODEL//\//-}"
  STAMP=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
  RUNS="/mnt/sdd3/xuancheng/${BENCH}-original-runs"
  NAME="skillgen_${BENCH}_${MODEL_TAG}_w${SKILLOPT_WORKERS}_rep$REP"
  if [[ $BENCH == bird ]]; then NAME="${NAME}_sql300"; fi
  NAME="${NAME}_${STAMP}_full"
  RESULT_DIR="$RUNS/$NAME"
  SESSION="skillgen-${BENCH}-${MODEL_TAG//./-}-${STAMP}-rep$REP"
  mkdir -p "$RUNS" && mkdir -m 700 "$RESULT_DIR" || exit 1
  git rev-parse HEAD > "$RESULT_DIR/commit.txt" || exit 1
  unset LLM_TRACE_DIR
  if [[ ${TRACE:-0} == 1 ]]; then export LLM_TRACE_DIR="$RESULT_DIR/traces"; fi

  cmd=("${base[@]}" --config "$REPO/config.yaml" --output "$RESULT_DIR/test")
  tmux -L "$SESSION" new-session -d -s "$SESSION" -c "$RESULT_DIR" bash -c '
    out=$1
    shift
    "$@" > "$out/run.log" 2>&1
    rc=$?
    echo "$rc" > "$out/exit.code"
    exit "$rc"
  ' _ "$RESULT_DIR" "${cmd[@]}" || exit 1
  printf '结果目录  %s\n日志  tail -f %s/run.log\n会话  tmux -L %s attach -t %s\n' \
    "$RESULT_DIR" "$RESULT_DIR" "$SESSION" "$SESSION"
)
```

</details>

## 4. 启动一组并核对结果

格式为 `run_skillgen 任务 重复编号`。下面一行只启动一个独立的 tmux 会话，训练结束后自动评测 test。

```bash
run_skillgen searchqa 1
```

例如，第 2 次运行 TriviaQA 用 `run_skillgen triviaqa 2`，第 3 次运行 BIRD 用 `run_skillgen bird 3`。

记下打印的结果目录。`commit.txt` 记录代码版本，`run.log` 记录进度。`exit.code` 为 `0` 时再核对测试题数和指标。启用 Trace 后，答题和优化调用分别保存在 `traces/target.jsonl` 和 `traces/optimizer.jsonl`。

| 相对结果目录的路径 | 内容 |
|---|---|
| `test/summary.json` | 查看 `skill_deployed`、`baseline` 和 `final`。未部署 skill 时，`final` 沿用基线结果 |
| `test/baseline.jsonl`、`test/skill.jsonl` | 逐题前测和后测，后者仅在部署 skill 后生成 |
| `artifacts/runs/*/token_usage.json` | SearchQA 训练与验证用量 |
| `test/artifacts/runs/*/token_usage.json` | TriviaQA 和 BIRD 训练与验证用量 |
| `test/test_token_usage.json` | 仅含测试用量。统计训练 LLM 成本时另排除 `embed` 调用 |
