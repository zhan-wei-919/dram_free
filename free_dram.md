

## 0. 问题

从 SSD 加载前缀 KV 并只把 DRAM 作为中转，在什么条件下不会增加单个请求的延迟、也不会降低系统吞吐？如果藏不住，多出来的延迟是多少？

------

## 1. 符号与假设

### 1.1 符号

**硬件**

| 符号      | 含义                        | 单位    |
| --------- | --------------------------- | ------- |
| $v,\ v_w$ | SSD 读、写带宽              | 字节/秒 |
| $u$       | 主机内存 → 显存带宽（PCIe） | 字节/秒 |

**模型**

| 符号      | 含义                                                         | 单位       |
| --------- | ------------------------------------------------------------ | ---------- |
| $L,\ L_f$ | 总层数、全注意力层数                                         | 层         |
| $b$       | 每个 token 在所有全注意力层上的 KV 合计                      | 字节/token |
| $a$       | 每个新 token 与上下文长度无关的计算时间（MLP/MoE、投影、线性注意力层） | 秒/token   |
| $c$       | 全注意力层上，每对"新 token × 上下文 token"的计算时间        | 秒/对      |

**单个请求**

| 符号      | 含义                                                        |
| --------- | ----------------------------------------------------------- |
| $H$       | 复用的前缀长度（token）                                     |
| $\varphi$ | 前缀里需要从 SSD 读的比例，其余 $(1-\varphi)H$ 已经在显存里 |
| $C$       | 需要新算的 token 数                                         |
| $n$       | 流水线分段数                                                |
| $W$       | 提前量：调度器在 GPU 轮到该请求之前多久开始为它加载         |

**两个派生特征量**

$$
 H^* = \frac{a}{c},\qquad C_\infty = \frac{b}{c,\min(u,v)}
 $$

### 1.2 假设

- (A1) 线性：读写时间正比于字节数，计算时间正比于运算量。
- (A2) 单服务台：SSD、PCIe、GPU 各自同一时刻只处理一段，且按顺序处理。
- (A3) 依赖：第 $i$ 段的 KV 全部进入显存后，才能开始第 $i$ 段的计算。
- (A4) 基准：所有 KV 已在显存里时，计算耗时为 $T_0 = T_{\text{comp}}$，延迟定义为 $\Delta = T - T_0$。
- (A5) 均匀分段：每段分到 $1/n$ 的加载量和 $1/n$ 的计算量（第 8 节讨论不均匀的情况）。
- (A6) 多请求时，SSD 的读和写按时间分摊。

------

## 2. 单个请求的两段时间

### 2.1 计算时间

在因果注意力下，第 $i$ 个新 token（$i = 1, \dots, C$）要看 $H$ 个前缀 token 和它前面的 $i$ 个新 token：

$$
 T_{\text{comp}} = \sum_{i=1}^{C}\big(a + c,(H + i)\big) \approx aC + cCH + \tfrac{c}{2}C^2 = cC\Big(H + H^* + \tfrac{C}{2}\Big)
 $$

### 2.2 加载时间

只有 $\varphi H$ 个 token 要从 SSD 读，经过两跳：

$$
 T_v = \frac{\varphi H b}{v},\qquad T_u = \frac{\varphi H b}{u}
 $$

### 2.3 无量纲比值

$$
 \alpha = \frac{T_v}{T_{\text{comp}}},\qquad \beta = \frac{T_u}{T_{\text{comp}}}
 $$

$\alpha$ 是"SSD 读这次请求所需的时间"与"GPU 算这次请求所需的时间"之比，$\beta$ 是 PCIe 的对应比值。

------

## 3. 单请求流水线

### 3.1 建模

每段依次经过三道工序：

$$
 s_1 = \frac{T_v}{n},\qquad s_2 = \frac{T_u}{n},\qquad s_3 = \frac{T_{\text{comp}}}{n}
 $$

记 $e_{j,i}$ 为第 $i$ 段在第 $j$ 道工序的完成时间。由 (A2)(A3)：

$$
 e_{j,i} = s_j + \max\big(e_{j-1,i},\ e_{j,i-1}\big),\qquad e_{0,i} = e_{j,0} = 0
 $$

### 3.2 引理（流水车间完成时间）

$$
 T(n) = e_{3,n} = \sum_{j=1}^{3}s_j + (n-1)\max_j s_j
 $$

**证明**：把每个 $(j,i)$ 看成权重为 $s_j$ 的节点，从 $(j-1,i)$ 和 $(j,i-1)$ 各连一条边到 $(j,i)$。由递推式，$e_{3,n}$ 等于从 $(1,1)$ 到 $(3,n)$ 的最长路径权重。

任一条这样的路径都恰好有 $n+2$ 个节点，并且每道工序至少经过一次。设路径在工序 $j$ 上横走了 $t_j$ 步，则 $\sum_j t_j = n-1$，路径权重为 $\sum_j s_j(1+t_j)$。把全部 $n-1$ 步都放在 $s_j$ 最大的工序上时权重最大，最大值就是上式。$\blacksquare$

### 3.3 定理一（单请求延迟）

把 $s_j$ 代入引理，减去 $T_0$，再除以 $T_0$：

$$
 \boxed{\ \frac{\Delta(n)}{T_0} = \frac{\alpha+\beta}{n} + \frac{n-1}{n}\Big(\max(\alpha,\beta,1) - 1\Big)\ }
 $$

第一项是灌满流水线的开销，第二项是瓶颈错配的开销。

**推论：**

1. 当 $\max(\alpha,\beta) \le 1$ 时，$\Delta(n) = \dfrac{T_v + T_u}{n} \to 0$，分得越细，延迟越接近零。
2. 当 $\max(\alpha,\beta) > 1$ 时，$\Delta(\infty) = \max(T_v, T_u) - T_{\text{comp}} > 0$，怎么分段都消除不了。
3. 不分段（$n = 1$）时，$\Delta(1) = T_v + T_u$，加载时间完全暴露。

### 3.4 定理二（加入提前量）

如果加载提前 $W$ 秒开始，而 GPU 在时刻 0 才能开始处理这个请求，那么：

$$
 \boxed{\ \Delta(n, W) = \big(\Delta(n) - W\big)^{+}\ }
 $$

**证明**：加载工序整体平移 $-W$，并加一个虚拟起点约束"计算不早于 0"。这时最长路径只有两类：一类从虚拟起点出发、只走计算工序，长度 $T_0$；另一类从 $(1,1)$ 出发，长度 $T(n) - W$。所以 $T = \max(T_0,\ T(n) - W)$。$\blacksquare$

轻负载时 $W = 0$；重负载时 $W$ 由调度器多早开始加载决定，不一定等于整个排队时间。

------

## 4. 核心：新 token 门槛

### 4.1 展开 $\alpha$

把第 2 节的两个时间代入：

$$
 \alpha = \frac{\varphi H b / v}{cC\big(H + H^* + \frac{C}{2}\big)}
 = \frac{b}{cv}\cdot\frac{1}{C}\cdot\varphi\cdot\frac{H}{H + H^* + \frac{C}{2}}
 $$

$\beta$ 的形式完全相同，只是把 $v$ 换成 $u$。两者取较紧的那个，就是把带宽换成 $\min(u,v)$：

$$
 \boxed{\ \max(\alpha,\beta) = \frac{C_\infty}{C}\cdot\varphi\cdot\frac{H}{H + H^* + \frac{C}{2}}\ }
 $$

### 4.2 定理三（能藏住的条件）

$$
 \max(\alpha,\beta) \le 1
 \iff
 \tfrac{1}{2}C^2 + (H + H^*),C - \varphi,C_\infty H \ \ge\ 0
 $$

解这个关于 $C$ 的二次不等式：

$$
 C \ \ge\ C_{\min} = \sqrt{(H+H^*)^2 + 2\varphi C_\infty H}\ -\ (H+H^*)
 $$

当 $C \ll H$ 时（agent 场景的典型情况）：

$$
 \boxed{\ C_{\min} \approx C_\infty\cdot\varphi\cdot\frac{H}{H+H^*}\ }
 $$

### 4.3 $C_\infty$ 的物理含义

$$
 C_\infty = \frac{b/\min(u,v)}{c}
 = \frac{\text{读进一个历史 token 的 KV 所需时间}}{\text{一个新 token 对一个历史 token 做注意力所需时间}}
 $$

每个历史 token 只需读进来一次，但要被 $C$ 个新 token 各看一遍。只要 $C$ 次"看"的总时间不少于"读"的时间，加载就能被藏住。

### 4.4 三种情况

- **长前缀（$H \gg H^\*$）**：$C_{\min} \to \varphi C_\infty$，与 $H$ 无关。原因是加载正比于 $H$、注意力计算正比于 $CH$，比较时 $H$ 被约掉，只看新 token 的绝对数量。
- **短前缀（$H \ll H^\*$）**：$\alpha \approx \varphi\cdot\dfrac{H}{C}\cdot\dfrac{b}{a,v}$，退化成读放大 $r = H/C$ 乘以一个常数产出速度的旧模型。所以旧模型只是这个极限下的特例。
- **一般情况**：因为

$$
 \frac{\partial}{\partial H}\Big(\frac{H}{H+H^*}\Big) = \frac{H^*}{(H+H^*)^2} > 0
 $$

$C_{\min}$ 随 $H$ 单调上升，但有上界 $\varphi C_\infty$。前缀长度的影响是饱和的。

### 4.5 命中率怎么起作用

设 prompt 总长为 $P$，命中率为 $h$，则 $C = (1-h)P$，$H = hP$。在长前缀极限下：

$$
 \max(\alpha,\beta) \approx \frac{\varphi,C_\infty}{(1-h),P}
 $$

命中率本身不出现在判据里，它通过 $C$ 起作用；而 $\varphi$（前缀里有多少要从 SSD 读）是直接的乘数。

### 4.6 对模型结构的依赖

1. $b = L_f,b_\ell$，$c = L_f,c_\ell$，所以 $C_\infty = \dfrac{b_\ell}{c_\ell \min(u,v)}$，与全注意力层有多少层无关。
2. $H^* = \dfrac{a}{L_f,c_\ell}$：全注意力层越少（比如混合线性注意力模型），$H^*$ 越大，要到更长的前缀才进入"只看 $C$"的区间。
3. 滑动窗口层或稀疏注意力层的计算不随 $H$ 增长，应当计入 $a$ 而不是 $c$。如果所有层都是这样，就退回旧模型。
4. 线性注意力层的状态检查点（固定大小 $S$）给加载时间加了一个常数：$T_v \to T_v + S/v$。前缀很长时可以忽略。

------

## 5. 分段大小与固定开销

设每次 I/O 有固定开销 $\tau$，则 $s_1 = T_v/n + \tau$。要让计算一直是瓶颈，需要 $s_1 \le s_3$：

$$
 \frac{T_v}{n} + \tau \le \frac{T_{\text{comp}}}{n}
 \iff
 n \ \le\ n_{\max} = \frac{(1-\alpha),T_{\text{comp}}}{\tau}
 $$

换成每段新算的 KV 量 $m = Cb/n$，就是：

$$
 m \ \ge\ m_{\min} = \frac{Cb,\tau}{(1-\alpha),T_{\text{comp}}}
 $$

这时残余延迟约为 $\dfrac{T_v + T_u}{n} + \tau + \tau_u$，在 $n^* = \min(n_{\max}, L)$ 处取得最小。$\alpha$ 越接近 1，$n_{\max}$ 越小，越不能切细。也就是说，$m$ 只在考虑固定开销时才以下界的形式进入条件，"能不能藏住"本身与 $m$ 无关。

------

## 6. 多请求稳态

### 6.1 利用率

设请求 $j$ 的参数为 $(C_j, H_j, \varphi_j)$。GPU 满载时，在一个足够长的时间窗口内：

$$
 \rho_{\text{SSD}} = \frac{\sum_j \varphi_j H_j,b/v\ +\ \sum_j C_j,b/v_w}{\sum_j T_{\text{comp},j}},
 \qquad
 \rho_{\text{PCIe}} = \frac{\sum_j \varphi_j H_j,b/u}{\sum_j T_{\text{comp},j}}
 $$

分子里，读的部分来自 SSD 命中，写的部分来自每个新算的 token 都要落盘一次（暂不计检查点）。

### 6.2 定理四（长前缀下的 SSD 预算）

取 $T_{\text{comp},j} \approx cC_jH_j$，并定义三个加权平均：

$$
 \bar C_H = \frac{\mathbb{E}[CH]}{\mathbb{E}[H]},\qquad
 \bar H_C = \frac{\mathbb{E}[CH]}{\mathbb{E}[C]},\qquad
 \bar\varphi = \frac{\mathbb{E}[\varphi H]}{\mathbb{E}[H]}
 $$

再记 $C^{(w)}_\infty = \dfrac{b}{c,v_w}$，得到：

$$
 \boxed{\ \rho_{\text{SSD}} \approx \frac{\bar\varphi,C_\infty}{\bar C_H} + \frac{C^{(w)}_\infty}{\bar H_C} < 1\ }
 $$

读的那一项取决于新 token 数（按前缀长度加权），写的那一项随前缀变长而变小：每个新 token 只写一次，但它的计算量随前缀线性增长。

如果 $\rho \ge 1$，读请求的积压会以 $(\rho - 1)T$ 的速度线性增长，此时系统由 SSD 决定吞吐，排队也救不回来。

### 6.3 排队下的加载时间

用 Kingman 的 G/G/1 近似，加载的平均逗留时间为：

$$
 \mathbb{E}[S] \approx s\left(1 + \frac{\rho}{1-\rho}\cdot\frac{c_a^2 + c_s^2}{2}\right)
 $$

其中 $s$ 是没有排队时的加载时间，$c_a$、$c_s$ 分别是到达间隔和服务时间的变异系数。再结合定理二，每个请求的延迟是 $\Delta_j = (S_j - W_j)^+$。因为 $\frac{\rho}{1-\rho}$ 在 $\rho \to 1$ 时发散，所以 $\rho < 1$ 只是必要条件，实际部署还要留出余量。

------

## 7. 写入与容量

### 7.1 写缓冲

记 $A(s,t)$ 为时间段 $(s, t]$ 内产出的字节数，$c_w = v_w(1 - \rho_{\text{read}})$ 为扣除读之后 SSD 剩余的写能力（$\rho_{\text{read}}$ 是 $\rho_{\text{SSD}}$ 里读的那一项）。缓冲占用满足 Reich 公式：

$$
 B(t) = \sup_{s\le t}\big{A(s,t) - c_w,(t-s)\big}
 $$

需要 $B_{\max} \ge \sup_t B(t)$。如果以峰值 $k_p > c_w$ 持续 $\theta$ 秒，就需要 $B_{\max} \ge (k_p - c_w),\theta$。

### 7.2 保留时长和磨损

池子容量为 $C_{\text{pool}}$、写入速率为 $k_w$（包含检查点）时，近似先进先出：

$$
 T_{\text{ret}} = \frac{C_{\text{pool}}}{k_w}
 $$

一段前缀从 SSD 命中，需要它已经被显存淘汰、但还留在池子里，也就是复用间隔 $\delta t$ 满足 $T_{\text{GPU}} < \delta t < T_{\text{ret}}$。所以 $\varphi$ 是 $C_{\text{pool}}$ 的函数，不能随意设定。磨损方面：

$$
 \text{DWPD} = \frac{86400,k_w}{C_{\text{drive}}}
 \ \overset{C_{\text{pool}} = C_{\text{drive}}}{=}\
 \frac{24\ \text{h}}{T_{\text{ret}}}
 $$

------

## 8. 数值核对

### 8.1 参数

除了硬件规格，其余参数都是我的假设，文章没有给出：

- 硬件：7450 PRO 单块顺序读 6.8 GB/s、顺序写 5.3 GB/s，两块合计 $v = 13.6$、$v_w = 10.6$ GB/s；$u \approx 50$ GB/s（我的估计）。
- 算力：MI355X 的 BF16 稠密算力为 2,516 TFLOP/s，8 卡按 40% 有效利用率算，约 8 PFLOP/s。
- 模型：假设 24 层 MLA 沿用 Kimi K2 的配置（64 头，潜在维度 512 加 RoPE 64，KV 用 BF16），则 $b \approx 27.6$ KB/token。每对的注意力计算量，吸收写法约 3.3 MFLOP，不吸收写法约 1.0 MFLOP，对应 $c \approx 0.41$ ns 或 $0.125$ ns。按约 32B 激活参数估算 $a \approx 64$ GFLOP，约 8 μs。

### 8.2 特征量

|                           | 吸收写法 | 不吸收写法 |
| ------------------------- | -------- | ---------- |
| $H^*$                     | ≈ 19K    | ≈ 64K      |
| $C_\infty$（受 $v$ 限制） | ≈ 4.9K   | ≈ 16K      |
| $C_\infty$（受 $u$ 限制） | ≈ 1.3K   | ≈ 4.4K     |
| $C^{(w)}_\infty$          | ≈ 6.3K   | ≈ 21K      |

受 SSD 限制的门槛比受 PCIe 限制的高得多，所以 $v$ 才是起约束作用的那个带宽。

### 8.3 单个请求

取 AgentX 的典型一轮：输入中位数 142K token，其中 96% 以上是已见过的前缀，即 $H \approx 136$K、$C \approx 6$K，并设整段前缀都从 SSD 读（$\varphi = 1$）：

|                        | 吸收写法     | 不吸收写法  |
| ---------------------- | ------------ | ----------- |
| $T_v$                  | 0.28 s       | 0.28 s      |
| $T_{\text{comp}}$      | 0.39 s       | 0.15 s      |
| $\alpha$               | 0.71，能藏住 | 1.8，藏不住 |
| $\Delta(1)$，不分段    | ≈ 0.35 s     | ≈ 0.35 s    |
| $\Delta(24)$，按层流水 | ≈ 15 ms      | ≈ 0.12 s    |

两种写法给出的结论正好落在临界线两侧，说明典型的一轮 agent 输入恰好处在临界区。按层流水对吸收写法的收益很大，对不吸收写法则只能把延迟压到 $T_v - T_{\text{comp}}$。

### 8.4 重负载

同容量对比实验里，池子最多供应了 16% 的 prompt token，而总命中率约 95%，所以 $\bar\varphi \lesssim 0.17$。代入定理四：读的那一项约 0.14 到 0.45，写的那一项约 0.05 到 0.15，合计 $\rho_{\text{SSD}} \approx 0.2$ 到 0.6，小于 1。这和"NVMe 与 DRAM 打平"的实验结果一致。

### 8.5 写入速率交叉验证

模型预测的满载写入速率是 $\dfrac{Cb}{T_{\text{comp}}}$：吸收写法约 0.42 GB/s，不吸收写法约 1.1 GB/s。实测方面，96 个会话时每小时写 3.5 TB（约 0.97 GB/s），而且其中一半以上是检查点，所以纯 KV 的写入少于 0.49 GB/s。这个数值和吸收写法那组参数在同一个量级，说明后者可能更接近实际情况，但这只是粗略的核对。

