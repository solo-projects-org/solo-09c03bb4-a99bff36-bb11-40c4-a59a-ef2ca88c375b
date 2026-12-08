# 验收报告：藏品图文检索双塔单步训练 API

日期：2026-12-08　工作区：`/workspace`（git 分支 `main`，初始提交 `5e74021`，本任务新增全部文件尚未提交）

## 1. 需求逐条落实

| 需求 | 落实情况 |
|---|---|
| 一件藏品多张照片/多份说明，同号图文组合都算正例 | `app/chunked_loss.py:build_positive_index_lists` 按藏品号做双侧笛卡尔正例表；样例 3 个藏品、6 图 8 文、16 个正例对（A:2×3、B:2×2、C:2×3） |
| FastAPI 单步训练接口，接收带藏品号的两组特征 | `POST /v1/train/step`（`app/main.py`、`app/schemas.py`），字段 `image_features/image_ids/text_features/text_ids`，另有 `score_cap`、可选 `learning_rate`；Swagger `/docs` 可用（7 条路径） |
| PyTorch CPU float64，两个固定初值线性投影 | `app/tower.py:DualTower`：两个无 bias `nn.Linear(..., dtype=float64)`，由固定种子 `20241208`、scale `0.1` 的 CPU 生成器确定性初始化；`GET /v1/initial-weights` 可取同一组初值，`POST /v1/reset` 复原 |
| 相似度取点积 | `S = P @ Q.T`，其中 `P = X @ W_imgᵀ`、`Q = Y @ W_txtᵀ` |
| 双向全批 softmax；逐条正例概率之和的负对数；两边均值等权合并 | 严格实现 `L = 0.5*(mean_i[-log Σ_{正文} softmax_row] + mean_j[-log Σ_{正图} softmax_col])`，见 `chunked_loss.py` 模块公式与 `chunked_statistics` |
| 返回本步损失和两塔参数梯度，用这组梯度一起做一次 SGD | 响应含 `loss`、`loss_image_to_text`、`loss_text_to_image`、`image_tower.weight_grad`(4×6)、`text_tower.weight_grad`(4×5)；`TrainingState.train_step` 在反向后用同一梯度对两塔执行 `W -= lr·g`（锁串行），响应另含 `weights_after_update` 与 `/v1/state` |
| 有样本缺正例就退回整步，下次仍用原权重 | 正例校验在任何权重/梯度改动之前；缺正例返回 `422 MISSING_POSITIVE` + `details`；实测拒绝后权重与步数逐元素不变，随后合法调用的损失等于固定初值基准 |
| 调用方可设同时保留的成对分数上限；放不下一行也要按限额算完前向反向 | `score_cap>=1` 分块：`iter_tiles` 保证每块 `r·c ≤ cap` 且恰好分区全矩阵；前向稳定在线 LSE 合并，反向自定义 `autograd.Function` 逐块重算分数并分块累加 `grad_P/grad_Q`；`cap=1`（每块 1 个分数、480 块）实测正确 |
| Docker Compose 启动 | `Dockerfile`（`python:3.11-slim-bookworm` + CPU torch 2.5.1+cpu + requirements，含 HEALTHCHECK）与 `docker-compose.yml`（端口、维度/种子/lr 环境变量、build mirror 构建参数）已提供 |
| 附正例跨块的 API 样例 | `samples/cross_block_request.json`（`score_cap=2 < 行宽 8`，1×2 块，每个藏品正例跨多块）、`samples/missing_positive_request.json`、`samples/curl_demo.sh`、`samples/README.md` |
| 小样例整批对照，损失和两塔梯度最大绝对差各 ≤ 1e-6 | `scripts/align_check.py` 用独立全矩阵参考经真实 TestClient 比对 11 个 cap；最差差值 损失 4.44e-16、图梯度 1.39e-17、文梯度 2.78e-17（阈值 1e-6） |
| 核对实际改动、试跑对齐和整步退回、写清结果与余项 | 本报告；`run_checks.sh` 一键跑 pytest + 对齐 + 起真实 uvicorn + HTTP 核验，结果 `ALL CHECKS PASSED` |

## 2. 交付文件

```
app/__init__.py            包与版本
app/config.py              环境变量配置（默认 6/5/4 维、seed 20241208、lr 0.05、默认 cap 4096）
app/schemas.py             请求模型：行数/宽度一致性、score_cap>=1
app/chunked_loss.py        分块/分块性质、正例索引、稳定 LSE、ChunkedBidirLoss 自定义反向（383 行）
app/tower.py               固定初值双塔、StepOutcome、TrainingState（锁、校验、SGD、退回）
app/main.py                FastAPI 路由与错误响应
scripts/gen_samples.py     确定性生成两份样例 JSON（纯 stdlib）
scripts/align_check.py     进程内 TestClient 整批对照 + SGD 公式校验（强制 1e-6）
scripts/live_check.py      对运行中 HTTP 服务做对照/退回/SGD 断言
run_checks.sh             一键：pytest → align_check → uvicorn → live_check
tests/test_chunked_loss.py 内核随机对照（5 形状×7 cap）、cap=1 大批次、分块分区性质、正例构造
tests/test_api.py          端到端 API：对齐、双向缺正例退回、SGD 状态、校验、reset
conftest.py                保证任意方式启动 pytest 都能 import app
samples/*.json, samples/curl_demo.sh, samples/README.md
Dockerfile, docker-compose.yml, requirements.txt, .dockerignore, .gitignore
README.md                  使用/原理/启动文档
REPORT.md                  本报告
```

## 3. 实测记录（均在本机 CPU 上完成）

环境：Linux x86_64，Python 3.11.2，PyTorch **2.5.1+cpu**（float64），FastAPI 0.115.6，
Pydantic 2.10.4，pytest 8.3.4，httpx 0.28.1，requests 2.32.3，jq 1.6，curl。
（系统 Python 无 pip/Docker；在 `/tmp/venv` 建虚拟环境并安装上述依赖，torch CPU wheel
从阿里云镜像下载校验完整后安装。）

### 3.1 单元/API 测试

`PY=/tmp/venv/bin/python bash run_checks.sh` 第 1 步（加入数字藏品号兼容测试前）：

```
55 passed, 1 warning in 3.40s
```

交付前又把请求 ID 类型放宽为 `str | int`（数字藏品号按 `str()` 归一，`1001` 与
`"1001"` 同号）并新增回归测试，最终全套：

```
PYTHONPATH=/workspace /tmp/venv/bin/python -m pytest tests/ -q
56 passed, 1 warning in 3.68s
```

覆盖：35 组“分块内核 vs 独立全矩阵参考”（m,n,d ∈ {(1,1,2),(2,3,4),(6,8,4),(10,12,5),(7,5,3)}，
cap ∈ {1,2,3,5,8,13,1000}）且收紧到 1e-10；cap=1 的 12×10×6 批次；5 组分块不超 cap 且
每对恰好覆盖一次；缺正例检测；多图多文全正例；API 5 个 cap 的 1e-6 对齐；图侧/文侧缺正例
退回且权重不变；数字藏品号（含数字孤儿号的错误详情）；真实 SGD 公式与步数推进；
cap=0/行数不一致/特征宽度不符/空批 422；reset 恢复固定权重。

### 3.2 小样例整批对照（任务硬性指标）

`scripts/align_check.py` 对 `samples/cross_block_request.json`（M=6,N=8,16 正例）经真实
FastAPI 应用发请求，参考实现为独立的全 M×N 矩阵 `logsumexp` + autograd：

| cap | 块数 | d_loss | d_grad_image | d_grad_text |
|---:|---:|---:|---:|---:|
| 1 | 48 | 4.44e-16 | 1.39e-17 | 2.78e-17 |
| 2 | 24 | 4.44e-16 | 1.39e-17 | 2.78e-17 |
| 3 | 18 | 4.44e-16 | 1.39e-17 | 2.78e-17 |
| 4 | 12 | 4.44e-16 | 1.39e-17 | 2.78e-17 |
| 5/6/7 | 12 | 2.22e-16 | 1.39e-17 | 2.78e-17 |
| 8/9 | 6 | 2.22e-16 | 1.39e-17 | 2.78e-17 |
| 16 | 3 | 0 | 1.39e-17 | 2.78e-17 |
| 48（单块） | 1 | 0 | 1.39e-17 | 1.39e-17 |

**最差最大绝对差：损失 4.44e-16 ≤ 1e-6；两塔梯度分别 1.39e-17、2.78e-17 ≤ 1e-6。**
SGD 校验（lr=0.07, cap=2）：`|W_img_after-(W0-lr·g)| = 0`、`|W_txt_after-...| = 8.7e-19`，
`/v1/state` 与响应后权重一致。

### 3.3 真实 HTTP 服务（uvicorn，容器 CMD 同款命令）

后台启动 `PYTHONPATH=/workspace python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`，
运行 `samples/curl_demo.sh` 与 `scripts/live_check.py`，以及 `run_checks.sh` 全流程：

- `GET /health` → `{"status":"ok","torch":"2.5.1+cpu","dtype":"float64","device":"cpu"}`；
- curl 演示中 cap=2 与 cap=1（均 lr=0，固定初值）返回**完全相同**的
  `loss=1.1284753073977711`、`loss_i2t=1.1379542889216463`、`loss_t2i=1.1189963258738962`，
  块数分别 24 / 48；梯度最大绝对值图塔 0.07797、文塔 0.19787；
- 缺正例样例 → `HTTP 422`，`error.code=MISSING_POSITIVE`，details 含
  `("image",0,"ART-ORPHAN-IMAGE")` 与 `("text",7,"ART-ORPHAN-TEXT")`；reset 后状态
  `step_count=0`，被拒后 `step_count` 与权重均不变；退回后首个合法调用损失仍为
  `1.1284753073977711`（证明下次仍用原权重）；
- `live_check.py` 结论 `LIVE CHECK RESULT: ALL CHECKS PASSED`：HTTP 下 cap=1/2/8
  对照差 ~1e-16/1e-17；SGD（lr=0.05）后权重公式差 0 / 3.5e-18，`step_count` 与响应
  `step` 同步 +1；
- 额外 24×20 随机批次（480 对、4 个藏品号双侧覆盖）：cap=1（480 块）、7（72 块）、
  200（3 块）对全矩阵参考的损失差 0、梯度差 ≤ 1.0e-17。

`run_checks.sh` 最终输出 `==> ALL CHECKS PASSED`（其启动的 uvicorn 由脚本 trap 清理，
复查 8000 端口已释放）。

### 3.4 编排文件静态核对

- `docker-compose.yml` 经 PyYAML 解析通过，服务含 build/ports/environment/healthcheck/
  restart；`Dockerfile` 关键指令（base 镜像、CPU torch、`COPY app`、uvicorn CMD、
  HEALTHCHECK）逐一存在；shell 脚本 `bash -n` 通过；全部 Python 文件 `py_compile` 通过。

## 4. 过程中发现并修正的问题（核对改动的一部分）

1. 初版测试参考实现把 M×N 正例掩码错误转置成 N×M 用于列方向——分数矩阵始终是
   M×N（行图列文），两个方向共用同一对齐掩码、列方向沿 dim=0 归约；已修正三处参考
   实现（**被测内核的列掩码构造本来就是对的**）。
2. 一个 SGD 断言里 `torch.tensor(嵌套列表)` 漏写 `dtype=float64`，默认按 float32 构造，
   造成 ~7e-9 的假偏差；显式 float64 后残差 7e-18，确认服务端更新精确。
3. 系统 jq 1.6 的该构建无 `abs` 内置，curl 演示改用 `if .<0 then -. else . end` 兼容写法。
4. `live_check.py` 初版把“3 次 lr=0 对照调用也递增 step_count”误判为异常；明确语义为
   “每个被接受的请求计一步，lr=0 是只算梯度的对照步且不改权重”，断言改为比较拒绝前后
   与 SGD 前后的增量。

## 5. 余项 / 限制（如实说明）

1. **本沙箱没有 Docker CLI 也没有 Docker 守护进程**（`docker: command not found`、
   无 `/var/run/docker.sock`，无 sudo），因此**没有实际执行 `docker compose up --build`**。
   已做的替代验证：compose YAML/Dockerfile 静态校验；容器 `CMD` 就是我实测启动并通过
   全部 HTTP 核验的 `uvicorn app.main:app`；镜像内依赖版本（torch 2.5.1+cpu、
   fastapi 0.115.6 等）与本机 `/tmp/venv` 完全一致且全部测试通过。在有 Docker 的环境
   执行 `docker compose up --build && bash samples/curl_demo.sh` 即可复现；若构建机访问
   官方 PyTorch 源慢，compose 注释/README 给了阿里云/清华镜像的构建参数覆盖方式
   （本环境正是用阿里云 `pytorch-wheels/cpu` 拿到同一 CPU wheel）。
2. 服务默认维度固定为 `IMAGE_FEATURE_DIM=6 / TEXT_FEATURE_DIM=5 / EMBED_DIM=4`，
   与随附样例一致；若调用方特征维度不同，需用环境变量/Compose 参数按新维度重启
   （接口会对宽度不符返回 `422 FEATURE_DIM_MISMATCH`，并通过 `/v1/config`、
   `/v1/initial-weights` 暴露形状与初值）。这是“固定初值投影”的固有要求。
3. 依赖安装在 `/tmp/venv`（沙箱临时环境），仓库本身只含 `requirements.txt`，不含
   虚拟环境或 167MB 的 torch wheel；评审机按 README 安装或直接用 Docker 即可。
4. 按约定**未执行 git commit**（用户未要求）；所有新增/修改文件目前为工作区未跟踪状态，
   `__pycache__` 与日志已清理且被 `.gitignore` 忽略。
5. 内存限额的保证是“分块尺寸与同时存活的成对分数张量 ≤ cap”的结构性保证，并有
   `iter_tiles` 性质测试与 cap=1 功能/精度测试；未做基于 RSS 的强制内存上限测量
   （PyTorch 临时张量分配与分配器缓存使 RSS 口径不等价于成对分数元素数）。

## 6. 一键复现

```bash
# 方式 A：本机已有 Python 3.11 + 依赖
PYTHONPATH=. python -m pip install torch==2.5.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
bash run_checks.sh

# 方式 B：Docker（在有 Docker 的环境）
docker compose up --build
bash samples/curl_demo.sh
BASE_URL=http://localhost:8000 python scripts/live_check.py
```
