# 藏品图文检索双塔 · 单步训练 API

FastAPI + PyTorch（CPU / float64）实现的图文检索双塔**单步训练接口**。一件藏品
可有多张照片、多份说明；**所有藏品号相同的图文组合都是正例**（多对多笛卡尔）。
每次调用返回本步损失与两塔线性投影的参数梯度，并用这组梯度对两个塔**一起做一次
SGD 更新**。支持调用方设置同时保留的成对分数上限 `score_cap`，前向与反向都按限额
分块算完（`cap=1`、甚至放不下一行也正确）。任何样本缺正例则**整步退回**，权重不变。
前向/反向全程使用**最大值平移（max-shift）稳定 softmax**：成对分数即使拉开 800 分
差距、或全部等于 `2**55`，损失与梯度仍精确有限；分数、损失、梯度或更新后权重一旦
超出 float64 有限范围，整步以 `422 NON_FINITE_COMPUTATION` 退回，两塔权重与步号保持
原值，下一批正常训练与未提交该失败请求时完全一致。

## 目录

```
app/
  config.py          环境变量配置（维度、固定种子、lr、默认 cap）
  schemas.py        请求体 pydantic 模型与校验
  chunked_loss.py   分块有界的双向 softmax 损失 + 自定义 autograd Function
  tower.py           固定初值双塔、TrainingState（锁、SGD、整步退回）
  main.py            FastAPI 路由
scripts/
  gen_samples.py        生成 samples/ 下确定性样例（stdlib）
  gen_edge_samples.py   生成两组数值边界样例 + 更新溢出请求（torch，按固定权重反解特征）
  align_check.py        小样例整批对照：真实 API vs 独立全矩阵参考（≤1e-6）
  edge_align_check.py   800 分差距 / 全相等 2**55 两组边界样例整批对照 + 422 退回核验
  live_check.py         对运行中的 HTTP 服务做对照 + 退回 + SGD 断言
  run_checks.sh 在上层仓库根目录
tests/               pytest：内核随机对照/分块性质/数值边界 + FastAPI 端到端
samples/
  cross_block_request.json      正例跨块样例（6 图 × 8 文，cap=2）
  missing_positive_request.json 缺正例退回样例
  edge_gap800_request.json      负例比正例高 800 分的边界样例（cap=1）
  edge_tied_2p55_request.json   16 个成对分数全等于 2**55 的边界样例（cap=1）
  edge_update_overflow_request.json  有限批次但 lr·g 更新溢出的 422 请求
  curl_demo.sh                  curl + jq 全流程演示（含三组边界样例）
  README.md                     样例结构说明
Dockerfile
docker-compose.yml
requirements.txt
run_checks.sh
REPORT.md            本次实现/测试结果/余项（实测数据）
```

## 损失定义（与任务逐条对应）

设图塔投影 `P = X W_imgᵀ`（M×D）、文塔投影 `Q = Y W_txtᵀ`（N×D），相似度
`S = P Qᵀ` 为点积。`PosT(i)` 是与第 i 张图同藏品号的全部文本，`PosI(j)` 对称。

```
L_i2t = mean_i [ -log( Σ_{j∈PosT(i)} exp(s_ij) / Σ_{j=0..N-1} exp(s_ij) ) ]
      = mean_i [ log Σ_j exp(s_ij) − log Σ_{j∈PosT(i)} exp(s_ij) ]
L_t2i = mean_j [ log Σ_i exp(s_ij) − log Σ_{i∈PosI(j)} exp(s_ij) ]
L     = 0.5 · (L_i2t + L_t2i)
```

即两个方向都对**全批候选**做 softmax，逐条取“正例概率之和”的负对数，两侧各求均值，
再等权合并。梯度由自定义 `torch.autograd.Function` 的精确解析反向给出，再经
`F.linear` 链式法则落到两个 `nn.Linear.weight`（形状 `(D, in_dim)`）。

## 成对分数限额 `score_cap`

`score_cap` 是“同一时刻内存中保留的成对分数元素数”上限（请求体字段，`>=1`）。
`chunked_loss.iter_tiles` 把 M×N 矩阵切成互不重叠的矩形块，每块元素数
`r·c ≤ cap`：

- `cap >= N`：每块跨全部列、含若干整行（`r_block = cap // N`）；
- `cap < N`（放不下一行）：每行切成宽度 `cap` 的 `1×cap` 段。

前向在每个块上做稳定的在线 log-sum-exp 合并（行/列全局归一化常数与正例常数都只
保留 O(M+N) 标量累加器）；反向**逐块重算分数**，按块计算 `dL/dS` 并分块累加
`grad_P`、`grad_Q`，因此全程不会出现完整 M×N 分数矩阵或梯度矩阵，`cap=1` 时每个
块只有一个分数，前向反向均能算完。

## 数值稳定性与非有限值整步退回

朴素写法 `exp(s − logsumexp(s))` 在两类合法 float64 输入上会失效，本服务均已修复：

- **成对分数全部相等且很大（如 `s_ij ≡ 2**55`）**：两个 log-sum-exp 都舍入到同一个
  浮点值，相减后真实的 `log(候选数)` 贡献被消成 0，损失静默变 0；同时
  `exp(s − lse)` 对每项都舍入成 1（而非 `1/N`），产生约 `2**54` 的虚假大梯度。
- **负例远高于正例（如差距 800）**：不含行/列最大值的块上 `exp(s − lse_tile)` 溢出
  为 `+inf`，再与掩码相乘得到 `inf × 0 = NaN`；NaN 梯度会污染两塔权重并让之后所有
  批次都失败（旧实现下接口直接 500、权重变成 `null`、步号仍前移）。

内核因此**只使用最大值平移形式**：每个指数都是 `exp(s − 该行/列的运行最大值)`，
指数恒 `≤ 0`，数学上不可能向上溢出；正例分布用
`where(掩码, exp(s − 正例最大值), 0)` 构造（掩码作用在指数*之前*，绝不做 `inf × 0`）。
损失不做两个同量级 LSE 的相减，而用计数尺度的等价式

```
L_line = log(Σ全部 exp(s − max_full))
       − log(Σ正例 exp(s − max_pos))
       + (max_full − max_pos)
```

主导项 `max_full − max_pos` 以两个最大值之差保留，而不是先取 `exp`（800 分差距下
后者会下溢成 0、把损失推成 +inf）。

以下任一情况发生时，接口在**改动任何权重之前**返回
`422 {"error":{"code":"NON_FINITE_COMPUTATION", ...}}`，两塔权重与 `step_count`
逐元素保持原值，随后的合法批次与从未提交该请求时结果一致：

1. 投影后的图/文嵌入非有限（点积分数无法安全计算，stage=`projection`）；
2. 前向损失非有限（成对分数超出 float64 有限范围，stage=`forward`）；
3. 反向梯度非有限（stage=`backward`）；
4. SGD 候选权重 `W − lr·g` 非有限（stage=`sgd_update`，更新前先校验候选再落盘）。

## 固定初值与状态语义

- 两个无偏置线性投影用确定性 CPU 生成器
  `torch.Generator().manual_seed(FIXED_INIT_SEED=20241208)` 生成
  `N(0, INIT_SCALE=0.1)` 的 float64 矩阵：图塔 `(EMBED_DIM=4, IMAGE_FEATURE_DIM=6)`、
  文塔 `(4, TEXT_FEATURE_DIM=5)`。每次进程启动 / `POST /v1/reset` 都回到同一组权重；
  `GET /v1/initial-weights` 可取出该固定初值供外部参考实现对齐。
- 每次成功调用：前向→反向→取两塔 `.grad`（响应返回）→**用这组梯度**执行
  `W_img ← W_img − lr·g_img`、`W_txt ← W_txt − lr·g_txt`（一起更新，锁串行化）。
  `lr` 取请求体 `learning_rate`，缺省为环境变量 `LEARNING_RATE=0.05`；传 `0` 只算
  梯度不改权重（便于对照）。响应还返回 `weights_after_update`。
- 缺正例（或维度不符/非有限值）在任何权重与梯度状态改动之前校验并拒绝：
  `422 {"error":{"code":"MISSING_POSITIVE", ..., "details":[...]}}`，权重与步数不变；
  下一次合法调用仍从原权重训练。

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查（CPU/float64/torch 版本） |
| GET | `/v1/config` | 当前维度、种子、lr、默认 cap |
| GET | `/v1/state` | 步数与**当前**两塔权重 |
| GET | `/v1/initial-weights` | 固定初始权重（对齐基准） |
| POST | `/v1/reset` | 恢复固定初值、步数清零 |
| POST | `/v1/train/step` | 单步训练（核心接口） |
| GET | `/docs` | Swagger UI |

`POST /v1/train/step` 请求体：

```json
{
  "image_features": [[0.1, ... 共 6 维], "..."],
  "image_ids": ["ART-A", "ART-A", "ART-B", "ART-B", "ART-C", "ART-C"],
  "text_features": [[... 共 5 维], "..."],
  "text_ids": ["ART-A","ART-A","ART-A","ART-B","ART-B","ART-C","ART-C","ART-C"],
  "score_cap": 2,
  "learning_rate": 0.05
}
```

响应关键字段：`loss`、`loss_image_to_text`、`loss_text_to_image`、
`image_tower.weight_grad`（4×6）、`text_tower.weight_grad`（4×5）、
`tile_count`、`batch.positive_pair_count`、`sgd_applied`、
`weights_after_update`。

## 启动方式

### Docker Compose（任务要求的启动方式）

```bash
docker compose up --build          # http://localhost:8000
bash samples/curl_demo.sh          # 正例跨块样例 + cap=1 + 退回演示
BASE_URL=http://localhost:8000 python scripts/live_check.py
```

构建默认从官方源装 CPU 版 torch；网络慢时可用构建参数/环境变量换镜像：

```bash
TORCH_INDEX_URL=https://mirrors.aliyun.com/pytorch-wheels/cpu \
PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
  docker compose up --build
```

可通过环境变量覆盖维度与超参：`HOST_PORT`、`IMAGE_FEATURE_DIM`、`TEXT_FEATURE_DIM`、
`EMBED_DIM`、`LEARNING_RATE`、`FIXED_INIT_SEED`、`INIT_SCALE`、`DEFAULT_SCORE_CAP`。
注意：样例与对照脚本按默认 6/5/4 维度生成；改维度后请重新生成/自备对应维度样例。

### 本地直接运行（无 Docker）

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install torch==2.5.1+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
PYTHONPATH=. python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 一键核验

```bash
bash run_checks.sh                 # pytest + 整批对照 + 起 uvicorn 跑 live_check
# 若 python3 没装依赖： PY=/path/to/venv/bin/python bash run_checks.sh
PYTHONPATH=. python scripts/edge_align_check.py   # 两组数值边界样例 + 溢出 422 核验
```

## 验证结论（摘要，完整实测见 REPORT.md）

- `pytest tests/`：**77 passed**（含原 56 项：5 种形状 × 7 种 cap 的内核随机对照、
  cap=1 大批次、分块不超限额且恰好覆盖全矩阵、API 对齐、双侧退回、SGD、校验、reset；
  新增 21 项：800 分差距与 `2**55` 全相等分数在 cap∈{1,2,3,16} 下的内核/API 对照、
  解析锚点、非有限分数 422、更新溢出 422、退回后下批一致性）。
- 两组边界小样例整批对照（cap = 1,2,3,4,16），双向损失、总损失与两塔梯度对独立
  全矩阵稳定参考的**最大绝对差全部为 0.000e+00**（阈值 1e-6）：
  - 800 分差距：总损失/双向损失 = 800.0，梯度有限且各 cap 完全一致；
  - 全相等 `2**55`：总损失/双向损失 = `log(2)=0.6931471805599453`，两塔梯度恰为 0。
- 更新溢出请求实测 `HTTP 422 NON_FINITE_COMPUTATION`（stage=`sgd_update`），权重与
  步号不变；其后正常批次与全新 reset 后直接发同一批次的结果逐元素相同。
- 常规小样例整批对照（cap = 1…48）：损失最大绝对差 **2.22e-16**，图塔梯度
  **1.73e-17**，文塔梯度 **2.78e-17**，均 ≪ 1e-6（修复未改变正常输入的数值结果）。
