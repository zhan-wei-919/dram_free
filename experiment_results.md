# DRAM-Free NVMe SSD KV-Cache Offloading 完整实测实验记录

> **实验日期**：2026-11-30  
> **测试平台**：远端实机 `gongsi`（8× RTX 5090 32 GiB + 2× Xeon Gold 6530 + 3.5 TB PCIe 4.0 x4 NVMe SSD）  
> **理论对应**：[free_dram.md](free_dram.md) 定理 1（三阶段流水线延迟 $\Delta(n)$）、定理 2（异步预取提前量 $W$）、定理 3（新 token 阈值 $C_\infty$ 与长前缀饱和）、定理 4（多请求稳态负载 $\rho_{\text{SSD}}$）及第 5 节（固定开销 $\tau$ 引起的 $n_{\max}$ 翻转）  
> **核心代码**：自研原生 vLLM V1 连接器 `DramFreeSSDConnector`（[dram_free_ssd/](dram_free_ssd/)）  
> **原始数据**：[results/qwen36_27b_e2e/](results/qwen36_27b_e2e/)

---

## 一、实验硬件与软件环境实测基线

### 1.1 服务器硬件拓扑（`gongsi`）

| 组件 | 规格与实测拓扑 |
| :--- | :--- |
| **GPU** | 8× NVIDIA GeForce RTX 5090（`sm_120`，每卡 32 GiB GDDR7，共 256 GiB；CUDA 13.0，Driver 580.65.06） |
| **GPU 互联** | PCIe Gen5 x16，**无 NVLink**；GPU 0–3 归属 NUMA 0（同节点 `NODE`），GPU 4–7 归属 NUMA 1（同节点 `NODE`），跨 NUMA 为 `SYS` |
| **CPU / 内存** | 2× Intel Xeon Gold 6530（64C/128T；NUMA 0 = CPU 0–31, 64–95；NUMA 1 = CPU 32–63, 96–127），503 GiB RAM（可用 389 GiB） |
| **NVMe SSD** | 1× 3.5 TB Union Memory UHXXXa PCIe 4.0 x4（`/dev/nvme0n1p1` 挂载 `/data1` ext4，可用 2.4 TB，**挂在 NUMA 1**，与 GPU 4–7 同 NUMA；`max_sectors_kb=128`，`scheduler=none`） |
| **容器与推理引擎** | `deepseek-v4-flash-auto:v1.0.0`（vLLM `0.1.dev20005+g75c2eef60`，PyTorch / Python 3.12，CUDA 13.0，FlashInfer + Triton/FLA GDN + Cutlass NVFP4） |

### 1.2 硬件底层带宽与理论假设实测校验（全量严格 `O_DIRECT`）

| 实测项 | 对应理论参数 / 假设 | 实测结果 | 工程启示 |
| :--- | :---: | :--- | :--- |
| **NVMe 峰值顺序读**（16T × 4 MiB） | $v$ | **7.01 GB/s** | 达到 PCIe 4.0 x4 物理上限 |
| **NVMe 随机块 8T 读粒度曲线** | 最小有效块大小 | 64 KB: `0.15 GB/s` · 256 KB: `0.59 GB/s` · 1 MB: `2.22 GB/s` · **4 MB: `5.95 GB/s`** · **16 MB: `6.85 GB/s`** | 单次 `O_DIRECT` 合并粒度必须 $\ge 4\text{ MB}$ |
| **NVMe 峰值顺序写**（8T × 4 MiB） | $v_w$ | **4.54 GB/s** | 后台异步落盘需限制写并发避免抢占读带宽 |
| **NVMe QD=1 固定开销** | $\tau$ | `64 μs`（16 KB–1 MB），`270–490 μs`（1–64 MB 线性拟合） | 过细切段会触发 §5 $n > n_{\max}$ 翻转 |
| **NVMe 读写并发叠加**（4 MB 块） | 假设 **(A6)** | `4R+2W` / `4R+4W` / `8R+2W` 实测 $R/v + W/v_w = \mathbf{0.987 \sim 1.069}$ | 高度吻合理论线性资源约束 (A6) |
| **PCIe Gen5 x16 传输（同 NUMA GPU 5）** | $u,\ \tau_u$ | **H2D = 54.8–55.0 GB/s**（$\tau_u = 6.85\,\mu\text{s}$），**D2H = 56.7–57.0 GB/s** | 跨 NUMA（GPU 1）D2H 暴跌 60% 至 **22.6 GB/s**，实验严格固定在 NUMA 1（GPU 4/5） |
| **NVMe 读 + PCIe H2D 同时运行** | 假设 **(A2)** | NVMe = **6.17 GB/s（100%）**，PCIe H2D = **51.77 GB/s（95%）** | 验证 Stage 1 (NVMe) 与 Stage 2 (PCIe) 高度解耦并行 |
| **RTX 5090 cuBLAS GEMM 算力** | $c$ | BF16 (FP32 acc): **227–244 TFLOP/s**；FP16 (FP16 acc): **342–437 TFLOP/s** | 远高于 PCIe 4.0 NVMe，高计算密度预填充下 $\alpha < 1$ |

---

## 二、原生 `DramFreeSSDConnector` 架构与关键工程优化

我们未依赖 LMCache，而是直接基于 vLLM V1 的 `KVConnectorBase_V1 + SupportsHMA` 与内置 `SimpleCPUOffloadScheduler` 实现了零侵入原生 DRAM-Free SSD 连接器（不修改镜像内任何原始文件，所有补丁以只读 `-v` 方式挂载）：

- **Stage 1（NVMe `O_DIRECT`）**：[_odirect_io.c](dram_free_ssd/_odirect_io.c)（C11 持久化线程池 + NUMA 绑核 + 4 MiB 自动子分条 + `pread`/`pwrite` 批量合并）。
- **Stage 2（Pinned Ring ↔ GPU DMA）**：[pipeline_backend.py](dram_free_ssd/pipeline_backend.py)（有界 Pinned Ring Buffer，默认 3 槽 / 256 MiB，零持久化 DRAM KV Cache；低优先级专用 CUDA Stream；有界写缓冲 $B_{\max}$ 背压）。
- **Stage 3（按段层间同步）**：[layout.py](dram_free_ssd/layout.py)、[connector.py](dram_free_ssd/connector.py)、[scheduler.py](dram_free_ssd/scheduler.py)（4 模式统一实现：`dram_cache` / `sync_bulk` / `sync_layerwise` / `async_prefetch`）。

### 2.1 实机剖析发现的 5 项核心性能与正确性修复

| 编号 | 问题现象 | 根因定位 | 修复方案与收益 |
| :---: | :--- | :--- | :--- |
| **1** | v1 实测 43 层 H2D 耗时 **90.08 ms（3.91 GB/s）** | slot-major 布局下 `cuMemcpyBatchAsync` 需发射 125×256 = **32,000 个小描述符**，CPU 发射阻塞 90 ms | v2 改为 **segment 内 tensor-major + 连续块合并的 `cudaMemcpyAsync` (1D) / `cudaMemcpy2DAsync` (2D)**，降至 125 次 DMA，H2D 缩短至 **7.32 ms（48.1 GB/s，提速 12.3×）**；`dram_cache` 改为 1-hop 直传，D2H 达 **50.3 GB/s** |
| **2** | 异构层（如 DeepSeek-V4 `cr=4/128` 交替）负载极度不均 | 简单按层数均分导致小层段仅 3 MB、大层段 >40 MB | [layout.py](dram_free_ssd/layout.py) 引入**精确动态规划（DP）按字节均衡划分** $n$ 个连续段 |
| **3** | 真实 `vllm serve` 首个冷请求 decode 期间触发 `AssertionError: assert request.is_finished()` | `SimpleCPUOffloadScheduler.request_finished()` 恒返回 `(False, None)`（用 refcount 护块），`get_finished()` 不应将仍在运行的请求放入 `finished_sending` | [connector.py](dram_free_ssd/connector.py) `get_finished()` 返回 `(None, recving_done or None)`，落盘完成统一经 `build_connector_worker_meta()` 上报 `SimpleCPUOffloadWorkerMetadata` |
| **4** | `sync_layerwise` 首次 SSD 命中触发 `IndexError: list index out of range` | `is_async=False` 时 vLLM `allocate_slots(..., delay_cache_blocks=False)` 立即为外部加载块打 `block_hash`，导致上游 `SimpleCPUOffloadScheduler` 把外部块重复算了双倍 | [scheduler.py](dram_free_ssd/scheduler.py) 在 `get_num_new_matched_tokens` 记录精确本地命中数 `num_computed_tokens`，在 `update_state_after_alloc` 中精准计算偏移 |
| **5** | `Qwen3.6-27B` 混合 Gated DeltaNet + Full Attention 在 `sync_layerwise` 命中后输出空串 | ① 64 层复用 16 块共享 HMA 显存，去重丢弃了 48 个层别名；② vLLM `gpu_model_runner.py` 第 4447 行 `preprocess_mamba()` 在第 4557 行 `start_load_kv()` 之前就拷贝了末尾 Mamba 状态块 | ① `_dedup_raw_kv_caches` 保留全部 64 个层别名，以最早层号归属分段并映射所有别名；② 在更早的第 4317 行 `handle_preemptions()` 仅同步预置末尾 Mamba 状态块并立即抢跑拉起其余 Full-Attention KV 块的 8 段流水线；③ 配套只读补丁 [patch_qwen_gdn_attention.py](dram_free_ssd/patches/patch_qwen_gdn_attention.py) |

---

## 三、实验阶段 A：43 层 DeepSeek-V4-Flash 异构 KV 实机微基准（RTX 5090 + `O_DIRECT` NVMe）

**测试脚本**：[tests/test_gongsi_vllm_integration.py](tests/test_gongsi_vllm_integration.py)（在 `deepseek-v4-flash-auto:v1.0.0` 容器、GPU 5、`/data1` NVMe `O_DIRECT` 上运行）。  
**Workload**：精确镜像 `DeepSeek-V4-Flash-NVFP4` 43 层异构 KV 结构（2 层 SWA-only + 21 层 `cr=4` MLA/Indexer + 20 层 `cr=128` MLA/Indexer，共 125 个异构非 4KB 对齐张量），64K 前缀（256 blocks × 256 tok/block），原始 KV = **352.3 MB**，4KB 对齐后 = **441.5 MB**（含 `cr=128` 小张量 4KB padding）；每轮均执行逐字节 bit-exact 校验。

### 3.1 Regime A：计算受限预填充（$\alpha = T_v / T_0 < 1$，纯 HBM 基线 $T_0 = 161.14\text{ ms}$）

| 模式 & 分段数 $n$ | v1 额外开销 $\Delta$ | **v2 实测 SSD 读 $T_v$ (带宽)** | v2 $\alpha = T_v/T_0$ | v2 H2D 发射 | **v2 端到端 Wall** | **v2 额外开销 $\Delta$（相对 HBM）** | 定理 1 理论预测 $\Delta(n)$ | Bit-Exact |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dram_cache` ($n=43$) | `74.2 ms` | `0.0 ms` | `0.00` | `4.8 ms` | **`165.1 ms`** | **`+4.0 ms` (+2.5%)** | $\approx T_u/n$ | ✅ |
| `sync_bulk` ($n=1$) | `145.3 ms` | `87.7 ms` (5.03 GB/s) | `0.54` | `3.7 ms` | `261.6 ms` | `+100.5 ms` (+62.4%) | $T_v+T_u \approx 95\text{ ms}$ | ✅ |
| `sync_layerwise` ($n=4$) | — | **`66.2 ms` (6.67 GB/s)** | `0.41` | `1.8 ms` | `181.2 ms` | **`+20.1 ms` (+12.5%)** | $(T_v+T_u)/4 = 18.3\text{ ms}$ | ✅ |
| **`sync_layerwise` ($n=8$)** | `46.1 ms` | `99.0 ms` (4.46 GB/s) | `0.61` | `2.7 ms` | **`177.0 ms`** | **`+15.8 ms` (+9.8%)** | $(T_v+T_u)/8 = 13.3\text{ ms}$ | ✅ |
| `sync_layerwise` ($n=16$) | — | `126.1 ms` (3.50 GB/s) | `0.78` | `3.8 ms` | `177.1 ms` | `+16.0 ms` (+9.9%) | 渐近被段间屏障/QD 拖尾抵消 | ✅ |
| `sync_layerwise` ($n=43$) | `176.0 ms` | `263.3 ms` (1.68 GB/s) | **`1.63`** | `7.6 ms` | `301.8 ms` | **`+140.6 ms` (+87.3%)** | **触发 §5 $n > n_{\max}$ 翻转**（$\alpha > 1$） | ✅ |

### 3.2 Regime B：短新 token / I/O 受限预填充（$\alpha = T_v / T_0 > 1$，纯 HBM 基线 $T_0 = 27.02\text{ ms}$）

| 模式 & 分段数 $n$ | SSD 读 $T_v$ (带宽) | $\alpha = T_v / T_0$ | 端到端 Wall | 额外开销 $\Delta$ | 定理 1 分支 2 对应解读 | Bit-Exact |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| `dram_cache` ($n=43$) | `0.0 ms` | `0.00` | `32.5 ms` | `+5.4 ms` | 纯 PCIe H2D 主导 | ✅ |
| `sync_bulk` ($n=1$) | `90.4 ms` (4.88 GB/s) | `3.35` | `128.8 ms` | `+101.8 ms` | $T_v + T_u$ 串行累加 | ✅ |
| **`sync_layerwise` ($n=8$)** | `98.2 ms` (4.50 GB/s) | `3.63` | **`114.9 ms`** | **`+87.9 ms`** | 仍比 bulk 少 14 ms，重叠掉 $T_0$ 并收敛至下界 $T_v - T_0$ | ✅ |
| `sync_layerwise` ($n=16$) | `132.2 ms` (3.34 GB/s) | `4.89` | `151.0 ms` | `+124.0 ms` | 过细分段导致有效 NVMe 带宽下降，反而拉高下界 | ✅ |

**阶段 A 关键结论**：
1. 在 $\alpha < 1$ 区间，`sync_layerwise (n=8)` 实测 $\Delta = \mathbf{15.8\text{ ms}}$（仅 +9.8%，距 `dram_cache` 仅差 11.8 ms），与定理 1 公式 $(T_v+T_u)/n$ 误差仅 2.5 ms；`n=4` 跑出 **6.67 GB/s**（PCIe 4.0 NVMe 峰值的 95%），与定理 1 误差仅 1.8 ms。
2. 当 $n$ 增至 `43` 时，单段 extent 数降至 3~5 个，NVMe 队列深度塌缩导致带宽从 `6.67 GB/s` 跌至 `1.68 GB/s`，使 $\alpha$ 从 `<1` 跃升至 `1.63 > 1`，$\Delta$ 反而暴涨至 `140.6 ms`——精准复现了 [free_dram.md](free_dram.md) §5 预言的 $n > n_{\max}$ 翻转现象。

---

## 四、实验阶段 B：真实 `vllm serve` 端到端实测（`Qwen3.6-27B-NVFP4`，2× RTX 5090）

**模型**：`/data1/models/unsloth/Qwen3.6-27B-NVFP4`（27B 稠密 NVFP4，64 层混合架构：**48 层 Gated DeltaNet 线性注意力 + 16 层 Full Attention GQA**，4 KV heads × 256 head_dim；全部 5 个 safetensors 分片经 `verification.tsv` SHA256 校验 PASS）。  
**部署拓扑**：`TP=2`（GPU 4/5，与 NVMe 同属 NUMA 1），`--enable-prefix-caching --mamba-cache-mode align --enable-chunked-prefill --max-model-len 24576 --num-gpu-blocks-override 48 --max-num-seqs 32`。  
**vLLM HMA 实测物理参数**（来自容器日志）：
- Attention 与 Mamba 对齐块大小：**1,568 tokens/block**（Mamba 页仅填充 0.13% 与 Full-Attn 完全等页）
- 64 层 `kv_caches` 映射为 **16 块唯一物理存储**（64 个层别名），单块大小 **`25,690,112 B`（24.5 MiB/rank，双卡合计 49.0 MiB/block）**
- 4KB `O_DIRECT` 对齐膨胀率：**0.00%**（`raw_bpb == aligned_bpb == 25,690,112 B`）
- 卸载池容量：`16 GiB/rank`（每卡 **668 个 offload 槽**，确保全程零卸载池淘汰；GPU HBM 限 48 块，每次回放前发送 3 条 9.5K 无关填充请求触发 100% 真实 LRU 显存淘汰）
- 原始 JSON 文件：
  - [dram_cache_n8.json](results/qwen36_27b_e2e/dram_cache_n8.json)
  - [sync_bulk_n1.json](results/qwen36_27b_e2e/sync_bulk_n1.json)
  - [sync_layerwise_n8.json](results/qwen36_27b_e2e/sync_layerwise_n8.json)
  - [async_prefetch_n8.json](results/qwen36_27b_e2e/async_prefetch_n8.json)
  - [trace_stats_r0.json](results/qwen36_27b_e2e/trace_stats_r0.json)

### 4.1 实验一（EXP1）：不同新 token 长度 $C_{\text{new}}$ 与长前缀 $P$ 扫描（2 轮均值）

#### 表 4.1A：4 种模式端到端 TTFT（ms）与内部耗时对比

| 测试用例 | 指标 | `dram_cache` ($n=8$) | `sync_bulk` ($n=1$) | **`sync_layerwise` ($n=8$)** | `async_prefetch` ($n=8$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`P12K_C64`**<br>~13.9K tok<br>双卡总加载 411 MB（+Mamba 154 MB = 565 MB） | Cold TTFT | `2044.4` | `2606.7` | `2612.8` | `2503.4` |
| | GPU HBM Hit ($T_0$) | `298.1` | `286.3` | `302.3` | `292.5` |
| | **Offload Hit TTFT** (t0 / t1) | **`285.0`** (`288.7` / `281.3`) | `371.6` (`357.5` / `385.8`) | **`331.3`** (`343.8` / `318.8`) | `445.5` (`439.4` / `451.6`) |
| | **$\Delta = \text{Hit} - T_0$** | `-13.1 ms` | `+85.3 ms` (+29.8%) | **`+29.0 ms` (+9.6%)** | `+153.1 ms` (+52.3%) |
| | Rank0 `ssd_io_ms` / `layer_wait_ms` | `0.0` / `0.48` | `63.0` / **`58.2`** | `72.7` / **`0.51`** | `91.4` / `0.0` |
| | `exact`（逐 token 一致） | `False` (2/2)* | **`True` (2/2)** | **`True` (2/2)** | **`True` (2/2)** |
| **`P12K_C1024`**<br>~15.7K tok<br>双卡总加载 514 MB（+Mamba = 668 MB） | Cold TTFT | `2232.9` | `2919.2` | `2789.1` | `2629.3` |
| | GPU HBM Hit ($T_0$) | `400.8` | `291.7` | `461.3` | `425.9` |
| | **Offload Hit TTFT** (t0 / t1) | **`193.1`** (`187.4` / `198.9`) | `404.7` (`410.2` / `399.2`) | **`284.8`** (`255.5` / `314.1`) | `329.6` (`325.2` / `334.1`) |
| | Rank0 `ssd_io_ms` / `layer_wait_ms` | `0.0` / `0.50` | `74.7` / **`76.5`** | `101.4` / **`28.4`** | `113.0` / `0.0` |
| | `exact` | `False` (2/2)* | **`True` (2/2)** | **`True` (2/2)** | **`True` (2/2)** |
| **`P12K_C3072`**<br>~18.0K tok（每轮全新 3K 后缀）<br>双卡总加载 462 MB（+Mamba = 617 MB） | Cold TTFT | `2262.0` | `2868.7` | `2768.2` | `2664.2` |
| | GPU HBM Hit ($T_0$) | `721.3` | `863.5` | `842.6` | `785.3` |
| | **Offload Hit TTFT** (t0 / t1) | **`745.8`** (`745.4` / `746.3`) | `988.9` (`1001.6` / `976.2`) | **`884.5`** (`869.1` / `899.9`) | `968.9` (`916.2` / `1021.6`) |
| | **$\Delta = \text{Hit} - T_0$** | **`+24.5 ms` (+3.4%)** | `+125.4 ms` (+14.5%) | **`+42.0 ms` (+5.0%)** | `+183.6 ms` (+23.4%) |
| | Rank0 `ssd_io_ms` / `layer_wait_ms` | `0.0` / `0.50` | `74.9` / **`67.9`** | `87.6` / **`6.67`** | `102.2` / `0.0` |
| | `exact` | **`True` (2/2)** | **`True` (2/2)** | **`True` (2/2)** | **`True` (2/2)** |
| **`P19K_C1024`**<br>~22.8K tok<br>双卡总加载 719 MB（+Mamba = **873 MB**） | Cold TTFT | `3176.4` | `4073.9` | `3927.0` | `3699.0` |
| | GPU HBM Hit ($T_0$) | `551.1` | `596.8` | `609.5` | `559.1` |
| | **Offload Hit TTFT** (t0 / t1) | **`324.9`** (`325.1` / `324.8`) | `472.1` (`473.5` / `470.7`) | **`398.8`** (`398.1` / `399.5`) | `497.9` (`502.5` / `493.3`) |
| | 相比 Cold Prefill 加速比 | `9.77×` | `8.63×` | **`9.85×`** | `7.43×` |
| | Rank0 `ssd_io_ms` / `layer_wait_ms` | `0.0` / `0.47` | `115.8` / **`110.7`** | `129.1` / **`8.31`** | `146.3` / `0.0` |
| | `exact` | **`True` (2/2)** | **`True` (2/2)** | **`True` (2/2)** | **`True` (2/2)** |

> **数据说明与严谨审计**：
> 1. **为何 `P12K_C1024` 与 `P19K_C1024` 出现 `Offload Hit < HBM_T0`（及 `sync_bulk` 在 `P12K_C1024` 少 1 块）**：`bench_qwen36_e2e.py` 的 prefix 带有余数尾巴，加上复用同一个 `_eval` 1K 后缀时跨过了一个 `1,568`-token 块边界，导致 `HBM_T0` 多算 1 块并落盘、回放时直接多命中这 1 块；同时因脚本将 `args.mode` 拼入重复 355 次的 prefix，`sync_bulk` 在 `P12K_C1024` 总长少 355 tok（`15,348` vs `15,703`）恰好未跨第 10 块边界（仅加载 9 块，呈正 $\Delta$）。详见第 5.3 节第 4 条根因分析。因此 `P12K_C64` 与 `P12K_C3072`（每轮后缀唯一）提供严格无偏的 $\Delta = \text{Hit} - T_0(\text{HBM})$，`P19K_C1024` 则在 4 种模式的 `Offload Hit` 间严格对齐（均加载 14/17 块）。
> 2. **为何 `sync` 模式 trace 中 `num_blocks` 比 `async_prefetch` 少 3 块**：`Qwen3.6-27B` 在 HMA 中有 3 组 Mamba 末尾状态块（每卡 3×25.69 MB = 77.1 MB），`sync` 模式在 `handle_preemptions()` 中同步预置这 3 块供 `preprocess_mamba()` 拷贝，trace 记录的是随后的流水线 Full-Attention 块数（`8/10/9/14` 块）；`async_prefetch` 将全部块（`11/13/12/17` 块）合并进单次后台异步读（双卡合计读取 **873.5 MB / 146.3 ms = 5.97 GB/s**）。
> 3. **关于 `dram_cache` 短后缀 `exact=False`**：3 种 NVMe SSD 模式在全部 4 场景 × 2 轮共 **24/24 次命中中保持 100% `exact=True`**；仅 `dram_cache` 在 `P12K_C64` 与 `P12K_C1024` 出现 `exact=False`（`P19K_C1024` 为 `True`，`P12K_C3072` 每轮换新后缀未做文本比对）。复查源码后已排除此前猜测的“异步 `submit_store` 写后读竞态”，完整根因分析与定位方案见第 5.3 节第 3 条。

---

### 4.2 实验二（EXP2）：4 并发多请求突发（验证定理 2 与定理 4）

4 条各自不同的 ~9.6K 前缀 + 1K 新 token 请求以 40 ms 间隔并发抵达（GPU 显存已完全淘汰，100% 从卸载池加载；`sync_layerwise` 每请求每卡加载 6 块流水线 + 3 块 Mamba = 9 块，`async_prefetch` 直接每请求每卡异步加载 9 块，4 请求双卡累计从 NVMe 读出 **1.85 GB**）：

| 模式 | Req 0 TTFT ($W=0$) | Req 1 TTFT | Req 2 TTFT | Req 3 TTFT (P99 / Max) | **Mean TTFT** | **4 请求总 Wall** | 每请求 `layer_wait_ms`（Rank 0） | 相对 `sync_bulk` 加速 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dram_cache` ($n=8$) | `265.8 ms` | `711.4 ms` | `902.1 ms` | `1094.2 ms` | **`743.4 ms`** | **`1406.9 ms`** | `0.45 / 0.48 / 0.52 / 0.49` | `2.24×` |
| `sync_bulk` ($n=1$) | `591.7 ms` | `1483.9 ms` | `2134.9 ms` | `2792.5 ms` | `1750.8 ms` | `3149.0 ms` | **`29.6 / 108.5 / 115.2 / 106.6`** | `1.00×` |
| **`sync_layerwise` ($n=8$)** | **`303.5 ms`** | **`819.2 ms`** | `1093.2 ms` | `1351.6 ms` | **`891.9 ms`** | `1677.7 ms` | **`0.50 / 0.54 / 0.59 / 0.53`** | **`1.88×`** |
| **`async_prefetch` ($n=8$)** | `430.2 ms` | `873.0 ms` | **`1074.0 ms`** | **`1258.5 ms`** | `908.9 ms` | **`1593.5 ms`** | `0.00 / 0.00 / 0.00 / 0.00` | **`1.98×`** |

#### 后台异步写盘统计（`trace_stats_r0.json`，每卡统计）

| 模式 | 总 store 次数 | 单次 payload / rank（双卡合计） | 平均 `ssd_io_ms` | 平均 `store wall_ms` | 说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `dram_cache` ($n=8$) | `129` | `102.76 MB`（205.5 MB） | `0.00 ms` | `15.72 ms` | 1-hop 直接 D2H 写入 Pinned DRAM |
| `sync_bulk` ($n=1$) | `127` | `102.76 MB`（205.5 MB） | `83.90 ms` | `161.50 ms` | 异步 `O_DIRECT` 落盘，双卡合计写速 ~2.45 GB/s（首次分配 ext4 extent） |
| `sync_layerwise` ($n=8$) | `129` | `102.76 MB`（205.5 MB） | `89.76 ms` | `130.50 ms` | 后台写与前向计算重叠，对在线 prefill 无阻塞 |
| `async_prefetch` ($n=8$) | `129` | `102.76 MB`（205.5 MB） | `88.95 ms` | `134.04 ms` | 同上 |

---

## 五、理论对照、工程发现与当前局限

### 5.1 与理论模型（[free_dram.md](free_dram.md)）的逐条对照

| 理论命题 | 理论预测 | 实测验证结果 | 吻合度 |
| :--- | :--- | :--- | :---: |
| **假设 (A2) & (A6)** | Stage 1 (NVMe) 与 Stage 2 (PCIe) 并行独立；混合读写满足 $R/v + W/v_w \le 1$ | 并发读+H2D 分别维持 **100% / 95%** 峰值；混合读写 $R/v+W/v_w = \mathbf{0.987\sim 1.069}$ | 高度吻合 |
| **定理 1（$\alpha \le 1$）** | 3 阶段按层分段流水线将延迟从 $T_v+T_u$ 降至 $(T_v+T_u)/n$ | 43 层微基准 `n=4/8` 实测 $\Delta = 20.1 / 15.8\text{ ms}$（理论 `18.3 / 13.3 ms`）；27B 真实 vLLM 上 `layer_wait_ms` 较 `sync_bulk` 下降 **10× ~ 167×**（`58~115 ms → 0.5~8.3 ms`），端到端相对 HBM 仅 **+5.0% ~ +9.6%** | 高度吻合 |
| **定理 1（$\alpha > 1$）** | I/O 受限时延迟收敛至 $T_v - T_0$ 下界，无法归零 | 43 层 Regime B（$T_0=27\text{ ms}, T_v=98\text{ ms}$）`sync_layerwise (n=8)` 仍比 `sync_bulk` 快 14 ms，并贴近下界 $T_v - T_0$ | 高度吻合 |
| **§5 固定开销翻转** | 分段超过 $n_{\max}$ 后因 $\tau$ 与 QD 跌落导致性能反转 | 43 层 `n=43` 时 NVMe 带宽由 `6.67 GB/s` 跌至 `1.68 GB/s`，$\Delta$ 反升至 `140.6 ms`；工程最优点落在 **`n=4~8`** | 精准复现 |
| **定理 2（提前量 $W$）** | $W=0$ 时层间流水线占优；$W>0$ 排队时跨请求异步预取最优 | 孤立单请求及突发 Req 0（$W=0$）：`sync_layerwise` 领先 `async_prefetch` **85~127 ms**；4 并发突发排队（$W>0$）：`async_prefetch` 拿到全 SSD 模式**最低 P99（`1258.5 ms`）与最快总 Wall（`1593.5 ms`）**，仅落后 1-hop `dram_cache` 13% | 精准验证 |
| **定理 3（$C_{\text{new}}$ 阈值）** | 新 token 越多计算占比越高，SSD 额外开销占比趋于 0 | `sync_layerwise (n=8)` 相对 HBM 额外延迟占比随 $C_{\text{new}}$ 增大从 **+9.6%**（64 tok）降至 **+5.0%**（3072 tok）；19K 长前缀较 Cold 提速 **9.85×** | 高度吻合 |

### 5.2 超出纯纸面模型的 3 项现实工程发现

1. **混合线性注意力（Gated DeltaNet / Mamba）引入不可按层隐藏的常数级前导项 $T_{\text{mamba}}$**
   - 在 `Qwen3.6-27B`（3:1 Gated DeltaNet + Full Attention）中，vLLM 必须在 Layer 0 前通过 `preprocess_mamba()` 统一拷贝前缀边界的 Mamba 状态块（3 块 ≈ `77.1 MB/rank`，NVMe 同步读约 `20 ms`）。
   - 该部分无法与模型前向重叠，相当于在定理 1 公式中增加一个**与前缀长度 $P$ 无关的常数项 $T_{\text{mamba}}$**（上下文越长其相对占比越小）；而纯 MLA / GQA 架构（如 DeepSeek-V4）无此项，流水线重叠更彻底。
2. **数据布局与 DMA 合并粒度是触达理论下界的决定性前提**
   - 硬件虽具备 PCIe Gen5（55 GB/s）与 NVMe（7 GB/s），但若采用细粒度 slot-major + `cuMemcpyBatchAsync`（32,000 描述符），仅 CPU 发射就耗时 **90 ms（3.9 GB/s）**，反超 SSD 读取时间；改为 **tensor-major + 1D/2D `cudaMemcpy2DAsync`** 合并为 125 次 DMA 后才释放出 **48~50 GB/s**。
   - NVMe 端 64 KB 随机读仅 `0.15 GB/s`，必须合并至 $\ge 4\text{ MB}$ 才能维持 `6~7 GB/s`。`Qwen3.6-27B` 因 HMA 自动对齐到 1,568 tok/block（24.5 MiB/block），天然消除 4KB padding（0.00%）并维持 ~6 GB/s 读速；反之对小张量占比高的模型（如 DeepSeek-V4 `cr=128` 层）需重点关注小块对齐膨胀与合并策略。
3. **跨 NUMA 带宽衰减与自适应混合调度**
   - 本次 2 卡实测刻意部署在与 NVMe 同属 NUMA 1 的 GPU 4/5（PCIe 55 GB/s）；摸底实测跨 NUMA（GPU 1 访问 NUMA 1 内存）D2H 直接暴跌 **60%（57 → 22.6 GB/s）**。后续 8 卡满载（GPU 0–3 位于 NUMA 0，GPU 4–7 位于 NUMA 1）若仅挂载单块 NUMA 1 NVMe，NUMA 0 四卡将面临明显跨节点瓶颈。
   - 定理 2 实测对比表明：最优生产策略应为**自适应混合模式**——队列空闲（$W=0$）走 `sync_layerwise (n=8)`，队列非空（$W>0$）自动切换 `async_prefetch`。

### 5.3 当前实验局限、已知问题与深度根因剖析（待补验证项）

1. **尚未打到定理 4 的单盘 NVMe 饱和拐点（$\rho_{\text{SSD}} \to 1$）**
   - **现象**：本次 2 卡 4 并发突发累计读 1.85 GB / 1.59 s ≈ `1.16 GB/s`，远低于单盘 `7.01 GB/s` 峰值。
   - **根因剖析**（对照 [free_dram.md](free_dram.md) 定理 4：$\rho_{\text{SSD}} = (\sum \varphi_j H_j b/v + \sum C_j b/v_w) / \sum T_{\text{comp},j}$）：本质是 2 卡跑 27B 稠密混合模型时，**GPU 算力消化 KV 的需求侧远小于 7 GB/s 单盘供给侧**：
     1. **模型计算密度高、KV 极瘦（分母大、分子小）**：`Qwen3.6-27B` 为稠密模型（每 token 过全量 27B 参数，$a$ 大），且 64 层中 48 层为线性注意力、仅 16 层为 Full-Attn（4 KV heads），双卡合计 $b \approx 32.8\text{ KB/tok}$。EXP2 单请求读 `462 MB` 在 7 GB/s NVMe 上仅需 `~66 ms`，但 2× RTX 5090 算完 ~1K 新 token + 16 decode token 需 `~350 ms`，单请求 $\alpha \approx 66/350 \approx 0.19$。即便 2 卡 100% 满载，纯读也最多把单盘推到 $\rho_{\text{read}} \approx 0.2$（`1.2–1.5 GB/s`），实测 `1.16 GB/s` 正好顶在该物理上限上。
     2. **突发短且几乎无并发写盘**：EXP2 仅 4 请求（总长 `1.59 s`），每请求 1K 新后缀不够凑满 1 个 `1,568`-tok 新块，故突发期间 $\rho_{\text{write}} \approx 0$，稳态队列尚未建立。
     3. **仅用 2 卡单副本**：`gongsi` 共有 8 卡共享单块 PCIe 4.0 NVMe。
   - **后续验证方向**：采用 **8 卡多副本共享单盘（`DP=4 × TP=2`）** 或换**激活参数小、高吞吐的 MoE 模型**（如 `DeepSeek-V4-Flash`），并在长前缀（64K–128K）+ 短新 token（64–256）+ 持续新块落盘条件下扫描到达率 $\lambda$，将 $\rho_{\text{SSD}}$ 推过 `0.8 → 1.0 → 1.2` 以实证 Kingman 排队拐点与有界写缓冲 $B_{\max}$ 背压行为。

2. **尚未覆盖真实线上碎片化前缀与多轮复用分布**
   - 本次受控实验为整段连续前缀，disk slot 合并度高；真实多轮对话 / Agentic（如 Mooncake、LMCache Agentic Traces）存在部分前缀命中、大量不连续 slot 碎片与高写放大，需补测碎片化下的有效 extent 大小与 NVMe 带宽衰减。

3. **`dram_cache` 短后缀基线存在 2 处输出不一致（`exact=False`）**
   - **现象**：3 种 SSD 模式全量 24/24 次命中保持 `100% exact=True`；唯独 1-hop `dram_cache` 在 `P12K_C64` 与 `P12K_C1024` 出现确定性 `[false, false]`（`P19K_C1024` 为 `[true, true]`，`P12K_C3072` 因每轮换新后缀未做文本比对）。
   - **排除的假说**：复查源码与 trace 时间戳后，**可排除此前猜测的“异步 `submit_store` 写后读竞态”**：
     - [pipeline_backend.py](dram_free_ssd/pipeline_backend.py) 中 `dram_cache` 的 `submit_store` 已显式调用 `d2h_event.synchronize()`，写入为 100% 同步阻塞完成，不存在异步残留；
     - [bench_qwen36_e2e.py](scripts/bench_qwen36_e2e.py) 在每轮测 `P12K_C64` 前均 `time.sleep(1.5)`，整个服务处于完全空闲状态。
   - **两大高嫌疑根因**：
     1. **（最高概率）NVFP4 + GDN + TP=2 在近似平局 token 上的浮点/kernel 路径差异，叠加脚本为不同模式生成了不同 prompt**：
        - `bench_qwen36_e2e.py` 将 `args.mode` 拼进了重复 355 次的 prefix（`[dram_cache_P12K_C64]` vs `[sync_layerwise_P12K_C64]`），4 模式实际跑的是略有不同的 prompt；
        - 4 份 JSON 中的 `hbm_text` 显示，以 `"1."` 结尾的合成 prompt 在 `"\n2.\n3."` vs `"\n\n"`、`"</think>"` vs `"Here's a thinking process:"`、`"text provided"` vs `"provided text"` 处极度接近 50/50 平局边界；
        - 尤其 `P12K_C1024` 中 `HBM_T0` 算了 `1,590` 新 token（eager 大矩阵 Cutlass NVFP4 GEMM + chunked GDN），而 `Offload Hit` 因跨块多命中 1 块只算 **`22` 个新 token**，直接掉进 `cudagraph_capture_sizes <= 32` 的 CUDA Graph / 小 batch kernel 路径，微小的数值差异即可导致两轮确定性同时翻车（`[false, false]`）；而 `P19K_C1024` 尾部剩 `802` tok 均在大 prefill 路径故 `[true, true]`。
     2. **（代码路径差异隐患，需同步排查加固）`dram_cache` 独有 1-hop 分支与 `load_stream` 缺前置事件同步**：
        - 3 种 SSD 模式均走 `is_single=True, host_indices=None`（经 ring buffer 中转），只有 `dram_cache` 走 `is_single=False, host_indices=disk_slots` 直接拷贝路径，且真实 LRU 淘汰后 `disk_slots` / `gpu_blocks` 为非连续映射；
        - [connector.py](dram_free_ssd/connector.py) 在 `handle_preemptions()` 调用 `load_blocks_blocking` / `start_sync_load` 向 `self.load_stream` 发射 H2D 前，未先让 `load_stream` 等待 `current_stream` 事件。SSD 模式有 `10–20 ms` CPU 读盘天然隔离，而 `dram_cache` 为 `0 ms` 微秒级抢跑发射，若本步 `execute_model` 在 `handle_preemptions()` 前在默认流上对 KV/Mamba 缓冲发过任何初始化操作，就只有 `dram_cache` 可能撞上流间写写竞态。
   - **定位与修复方案**：打印 `dram_cache` 的实际 `offload_text` 并去掉 prefix 中的 `args.mode` 即可 1 分钟区分嫌疑 ①（同义词级数值漂移）与嫌疑 ②（内存/流竞态）；同时在 `load_blocks_blocking` / `start_sync_load` 入口补充 `load_stream.wait_event(comp_ev)` 并增加非连续 slot 的 `dram_cache` 单元测试。

4. **实验一中 `P12K_C1024` 与 `P19K_C1024` 的跨块边界基线偏差（及 `sync_bulk` 少 1 块的联动现象）**
   - **根因剖析**（100% 源自 [bench_qwen36_e2e.py](scripts/bench_qwen36_e2e.py) 的两处脚本设计疏漏）：
     1. **忽略 prefix 余数尾巴导致跨过 `1,568`-token 块边界**：脚本写死了 `sfx_tag = f"{name}_eval" if c_tok < 1400 else f"{name}_t{trial}_fresh"`，误以为 `< 1400` tok 后缀凑不满 1 块而复用了同一个 `_eval` 后缀。但实际上 `P12K_C1024` 的 `Cold` 已有 `14,590 = 9 × 1568 + 478` tok（带 **478 tok 尾巴**），测 `HBM_T0` 加上 1,113 tok 的 `_eval` 后缀变成 `15,703 = 10 × 1568 + 23` tok，**刚好跨过第 10 块**——导致 `HBM_T0` 实算了 `1,591` tok 并把第 10 块（含 `_eval` 后缀）存进了卸载池；Phase 1B 回放同一 `_eval` 后缀时直接多命中第 10 块，尾部仅剩 **`23` tok** 要算，造成 `Offload Hit < HBM_T0`（`P19K_C1024` 同理：`Cold = 13 × 1568 + 1258`，加 `_eval` 跨过第 14 块，`HBM_T0` 算 `2,371` tok 而回放仅算 `803` tok）。
     2. **`args.mode` 嵌入重复 prefix 导致 `sync_bulk` 在 `P12K_C1024` 少命中 1 块**：由于 `make_prefix(f"{args.mode}_{name}", ...)` 重复了 355 次，`sync_bulk` 比 `sync_layerwise` 每次少 1 token，总长少 `355` tok（`15,348` vs `15,703`），**恰好未跨过 `15,680` 的第 10 块边界**，因此表 4.1A 中唯独 `sync_bulk` 在 `P12K_C1024` 加载 9 块、尾部算 1,236 tok 并呈正 $\Delta = +113\text{ ms}$，而另 3 种模式均加载 10 块、尾部算 22–23 tok 呈负 $\Delta$。
   - **修复方案**：① prefix 绝不嵌入 `args.mode`（4 模式完全同串），并用 tokenizer 严格对齐到 `block_size` 整数倍；② 将“固定短后缀的 `exact` 校验”与“每轮独立新后缀的 `TTFT` 测速”拆分，使所有场景均产出严格无偏的 $\Delta$。

5. **超大规模 MoE / MLA 模型端到端数据待补**
   - 284B `DeepSeek-V4-Flash-NVFP4`（43 层 MLA+SWA+Indexer）目前完成了 43 层真实硬件微基准，完整 8 卡 `vllm serve`（`DP=2, TP=4, EP=8`）待后台权重下载完成后补齐；另 `Qwen3.6-35B-A3B-NVFP4-Fast` 因 256 专家约 6 万个张量导致 safetensors 加载极慢（~11 分钟），本次改用同系列 27B 稠密混合架构，后续如需测 MoE 需配合预合并权重或更快加载格式。

---

## 六、复现方法与后续扩展

### 6.1 一键复现命令

```bash
# 1. 本地与远端单元测试（CPU + CUDA 4 模式 bit-exact）
PYTHONPATH=/home/zhanwei/project/dram_free python3 -m unittest discover -s tests -p "test_*.py" -v

# 2. gongsi 实机 43 层 DeepSeek-V4 异构 KV 微基准
docker run --rm --network none --gpus "device=5" \
  -v /data1/dram_free_exp:/exp -e PYTHONPATH=/exp/src -e TMPDIR=/exp/kv_pool \
  --entrypoint python3 deepseek-v4-flash-auto:v1.0.0 \
  /exp/tests/test_gongsi_vllm_integration.py

# 3. gongsi 实机启动 Qwen3.6-27B-NVFP4 服务（支持 dram_cache / sync_bulk / sync_layerwise / async_prefetch）
DISK_CAP_BYTES=17179869184 MAX_MODEL_LEN=24576 GPU_UTIL=0.75 \
EXTRA_VLLM_ARGS="--num-gpu-blocks-override 48 --max-num-seqs 32" \
  /data1/dram_free_exp/scripts/serve_qwen36_dram_free.sh sync_layerwise 8

# 4. 运行端到端 EXP1 + EXP2 压测
python3 /data1/dram_free_exp/scripts/bench_qwen36_e2e.py \
  --port 8123 --model qwen36-27b --mode sync_layerwise --segments 8 \
  --trace-dir /data1/dram_free_exp/logs --trace-prefix "trace_qwen36_sync_layerwise_n8_"
```

### 6.2 后续待测项
1. **`DeepSeek-V4-Flash-NVFP4`（284B-A13B）8 卡端到端实验**：后台 ModelScope 下载完成后，直接使用 [scripts/serve_v4_dram_free.sh](scripts/serve_v4_dram_free.sh) 以 `DP=2, TP=4, EP=8` 拉起实测 MLA+SWA+Indexer 极高压缩比下的端到端表现。
2. **高负载 $\rho_{\text{SSD}} \to 1$ 与真实线上 Trace 压测**：采用 8 卡多副本（`DP=4 × TP=2`）或 MoE 接入 Mooncake (`conversation_trace` / `toolagent_trace`) / `lmcache-agentic-traces`，做多轮长上下文到达率扫描，实证定理 4 的稳态临界到达率 $\lambda_{\max}$ 与写缓冲 $B(t)$ 曲线。
3. **验证并加固 `dram_cache` 与压测脚本**：在 [bench_qwen36_e2e.py](scripts/bench_qwen36_e2e.py) 中去掉 prefix 的 `args.mode` 耦合、按 `block_size` 严格对齐 prefix、拆分校验与测速后缀并记录 `offload_text`；在 [pipeline_backend.py](dram_free_ssd/pipeline_backend.py) 的 `load_blocks_blocking` / `start_sync_load` 补齐 `load_stream` 前置流同步并补非连续 slot 单元测试。
