# ArticLake Covar — 数据流水线与回测系统详解

## 当前实验协议（v9）

先运行 `conda activate artic_lake_env` 和 `python -m pytest -q`。训练命令、数据路径示例和 R 依赖见 [README](../README.md)。

### 时间切分与模型选择

- 日期区间左闭右开，要求 `train_start < train_end <= test_start < test_end`。训练窗口包含预留的验证期。
- 每次只训练一个时间折。设 `--n_splits 5 --fold_idx 2`，按时间等分成五段，前两段训练，第三段验证。索引从 0 开始，第 0 折没有训练历史，不能用作验证。默认 `-1` 表示最后一折。单折模式保留末尾 10% 作为验证期。
- 两个训练脚本都使用 `val_loss` 选权重，恢复最佳权重后才报告 `test_loss`。比较配置时只看验证指标。如果旧测试期已经用于选模型，应留出新的测试期。
- 训练前记录数据版本、起止时间、资产顺序、bar 大小、窗口、步长、预测期、随机种子和折号。改变原始文件内容时使用新的数据路径或缓存目录。

### 时间和单位

bar 按开盘时间标记，存储最后一笔报价。输入截止于 t 前一根 bar 的收盘。持有 H 根 bar 时，从该收盘价进入，在第 H 根未来 bar 收盘价退出。HY 使用入场报价和区间 [t, t + H × bar) 的 tick。结束边界上的 tick 属于下一期。即使 H = 1，也包括一次完整的价格变化。

| 变量 | 含义 |
| --- | --- |
| X[..., 0] | 混合合约每根 bar 的基点收益除以 CH0_INPUT_SCALE |
| 混合收益乘 M 的转置 | 单腿收益，单位为基点（bps） |
| Y、V | 重建后按 H 归一化并截断特征值的相关矩阵和每根 bar 的波动率 |
| D Y D，D = diag(V) | 每根 bar 的协方差（bps²），用于预测误差 |
| port_var | 持有期方差 H × wᵀ D Y D w（bps²） |
| port_ret | 同一持有期的组合收益（bps） |

历史波动率按单腿收益计算样本标准差。无波动合约使用活跃合约中的最大历史波动率，整窗无活跃合约时报告错误。独立预测器按单腿历史波动率执行 0.0001 bps 的流动性过滤。只有显式选择 `oracle` 时才把未来波动率作为外部波动率输入。PSD 修复保留 `clip`，不额外做 Ledoit–Wolf 收缩。

### 缓存和回测

窗口缓存版本为 `v9_close_to_close`，训练收益缓存版本为 `v6_ordered_returns`。两者都保留资产顺序。旧缓存文件保留在磁盘上，新运行会按新键重建。旧权重对应旧目标定义，应重新训练并单独保存新结果。

两种统计后端都报告各模型失败次数，汇总和统计检验使用共同成功样本。检查失败是否集中在异常行情。共同样本为空时终止比较。条件数指标取每个对称矩阵条件数的算术平均，奇异矩阵可产生无穷大。

---

## 可选离线缓存（artic-bars-v1）

[Colab 操作指南](colab_cache.md)包含小规模试跑、正式生成、校验和训练命令。
选择 `--prepared_cache` 时，数据加载器使用离线分片。省略该参数时，保留原来的 v9 流式窗口缓存。两种格式使用不同的目录，不能互换。

| 字段 | 数据含义 |
| --- | --- |
| manifest.json | 参数、资产顺序、原始文件元数据指纹、时间切分及各分片 SHA-256 |
| features、time_ns | 按 bar 存储的混合资产特征和 bar 起始时间（纳秒） |
| prices、returns | 单腿价格和按 3M 基准归一化的每根 bar 收益，供画图和传统模型拟合使用 |
| starts、target_end_ns | 分区内目标起始行与持有期结束时间（纳秒） |
| corr、vol、entry、exit | HY 相关矩阵、每根 bar 波动率、持有期起止价格 |
| last_quote | 最后一根 bar 的完整混合报价，支持跨分片填充和中断恢复 |

每个目标归属于起始行所在的分片。分片生成时向后读取足够的 tick 来计算完整标签，输入特征只使用目标开始前的历史。终点不完整或期间没有 tick 的目标不参与训练。三个分区各自从空历史开始。分片中保留的预热期标签只在历史长度足够时使用。

训练读取时只保留当前分片和上一分片结尾所需的历史窗口。组合回测会在内存中拼接传统模型拟合所需的连续训练收益，排除验证期。这个拟合区间与原始回测路径存在区别。比较两次实验时应记录缓存模式及实际拟合区间。改变特征公式、价格映射、HY 算法或存储结构时应更新格式版本并重新预处理。

---

## 历史设计记录（2026-05-01）

以下保留早期设计、问题清单与备选方案，便于追溯。旧版的时间边界、缓存、切分和回测说明以本文开头的当前协议为准。

## 目录

1. [系统全局架构](#1-系统全局架构)
2. [数据流水线](#2-数据流水线)
   - 2.1 [ArrowDataFetcher — 数据读取层](#21-arrowdatafetcher--数据读取层)
   - 2.2 [DataProcessor — 数据加工层](#22-dataprocessor--数据加工层)
   - 2.3 [HayashiYoshidaEstimator — 协方差估计器](#23-hayashiyoshidaestimator--协方差估计器)
   - 2.4 [CacheManager — 磁盘缓存层](#24-cachemanager--磁盘缓存层)
   - 2.5 [Dataset & DataLoader — PyTorch接入层](#25-dataset--dataloader--pytorch接入层)
3. [数据流水线：现存问题](#3-数据流水线现存问题)
4. [数据流水线：改进建议](#4-数据流水线改进建议)
5. [回测系统](#5-回测系统)
   - 5.1 [核心原理：Markowitz最小方差组合](#51-核心原理markowitz最小方差组合)
   - 5.2 [参与对比的策略与模型](#52-参与对比的策略与模型)
   - 5.3 [完整回测流程](#53-完整回测流程)
   - 5.4 [评估指标](#54-评估指标)
   - 5.5 [可视化输出](#55-可视化输出)
6. [回测系统：现存问题](#6-回测系统现存问题)
7. [回测系统：改进建议](#7-回测系统改进建议)

---

## 1. 系统全局架构

```
Arrow文件 (原始tick数据)
    │
    ▼
┌─────────────────────────────────┐
│  ArrowDataFetcher               │  ← 按日期过滤文件，流式读取原始 batch
│  [SOURCE 层]                    │
└──────────────┬──────────────────┘
               │ Iterator[pd.DataFrame]  (原始 tick 数据块)
               ▼
┌─────────────────────────────────┐
│  DataProcessor                  │  ← 聚合 bar、清洗、滑动窗口、HY 计算
│  [TRANSFORMER 层]               │
└──────────────┬──────────────────┘
               │ Iterator[(X, Y, V, P_start, P_end, T)]
               ▼
┌─────────────────────────────────┐
│  CacheManager                   │  ← 将处理结果写入 .npz 磁盘缓存
│  [MIDDLEWARE 层]                │
└──────────────┬──────────────────┘
               │ 缓存命中时直接 yield，否则透传并写盘
               ▼
┌─────────────────────────────────┐
│  StreamingCorrelationDataset    │  ← IterableDataset，按时间顺序 yield tensor
│  [SINK 层]                      │
└──────────────┬──────────────────┘
               │
               ▼
        PyTorch DataLoader
               │
       ┌───────┴────────┐
       ▼                ▼
   训练 / 验证        回测推断
```

整个系统采用**流水线式（pipeline）架构**：数据从磁盘流向模型，各层之间通过 Python generator 连接，内存中任何时刻只保留一个滑动窗口的数据，适合处理超大规模的 tick 数据集。

---

## 2. 数据流水线

### 2.1 ArrowDataFetcher — 数据读取层

**文件**：`src/artic_lake/data/arrow_fetcher.py`

#### 功能

- 从 `dataset/*.arrow` 格式的 IPC 文件读取原始 tick 数据。
- 建立**文件索引**（`.cache/file_index_*.json`），记录每个文件的时间范围，避免每次扫描全量文件。
- 根据 `start_date / end_date` 快速过滤相关文件（O(文件数) 而非 O(行数)）。
- 通过 `peek_available_assets()` 扫描全量 Arrow 文件，按交易量选出每个品种的 top-K 合约（`max_tenors`），结果缓存在 `.cache/arrow_assets_cache_*.json`。
- `iter_raw_data()` 按 `chunk_rows=10,000,000` 行为单位流式读取，并保证**同一时间戳的所有 tick 不被截断到两个 batch** （通过保留 `remainder` 实现）。

#### 关键参数

| 参数 | 默认值 | 含义 |
|---|---|---|
| `data_path` | `dataset/*.arrow` | Arrow 文件 glob 路径 |
| `chunk_rows` | 10,000,000 | 每个读取批次的最大行数 |
| `max_tenors` | 3 | 每个品种保留的合约数（按流动性排序） |

#### 资产命名规则

原始数据中的 `symbol` 字段通过 `SYMBOL_MAP`（`src/artic_lake/data/constants.py`）映射为人类可读名称，合约编号附在后面，例如：
```
CA -> Copper (Cu)
最终资产名: Copper (Cu)_1, Copper (Cu)_2, Copper (Cu)_3
```

---

### 2.2 DataProcessor — 数据加工层

**文件**：`src/artic_lake/data/processor.py`

这是整个数据流水线最核心的模块，负责将原始 tick 数据转换成模型可用的特征-标签对。

#### 主入口：`iter_process()`

```
原始 tick 流 → 累积 buffer → 达到 window+horizon 后批处理 → yield (X, Y, V, P_start, P_end, T) → 保留尾部 remainder
```

**流程图**：

```
for raw_chunk in raw_stream:
    1. _raw_to_bars_and_ticks(raw_chunk)  →  price_df (bar级), tick_df (tick级)
    2. 追加到 price_buffer / tick_buffer
    3. accumulated_len >= window_size + target_horizon ?
           YES → concat + clean_data + process_data → yield
                 → 保留最后 window_size 行作为下一轮的前缀
           NO  → 继续积累
```

#### 第一步：`_raw_to_bars_and_ticks()` — 从 tick 到 bar

1. **过滤**：只保留 `SYMBOL_MAP` 内的 symbol，要求 bid/ask > 0 且 bestBidSize + bestOfferSize ≥ 1。
2. **计算中间价**：`mid_price = (bestBid + bestOffer) / 2`。
3. **构建 bar**：按 `bar_size`（默认 `5min`）对时间向下取整，取每个 `(bar_time, asset_name)` 的**最后一条 tick** 作为 bar 数据（`drop_duplicates keep='last'`）。
4. **输出两张表**：
   - `price_df`：宽表，MultiIndex 列 `(feature, asset_name)`，特征包含 `mid_price, bestBidSize, bestOfferSize`
   - `tick_df`：长表，index=tick时间，列 `asset_name, mid_price`（供 HY 计算使用）

#### 第二步：`clean_data()` — 数据清洗

- 对 outright（非价差）合约：将非正价格置为 NaN。
- 对 spread（价差）合约：允许负价格，只将 NaN 填充。
- 最终用 `ffill` 向前填充，保证连续的时间序列。

#### 第三步：`process_data()` — 滑动窗口生成样本

这是最密集的计算步骤，对每个时间步 `t` 生成一个训练样本：

```
t = window_size, window_size+stride, window_size+2*stride, ...

X[t] = clean_returns[t-window_size : t]         # shape: (window_size, n_assets, 3)
                                                 # 3个特征: log-return, log-bid-size, log-ask-size

Y[t] = HY_correlation(ticks in [bar_t, bar_{t+horizon}])  # shape: (n_assets, n_assets)

V[t] = sqrt(diag(HY_cov))                       # shape: (n_assets,) 目标期间波动率

P_start[t] = mid_price[t]                       # shape: (n_assets,) 目标期间起始价格
P_end[t]   = mid_price[t + horizon - 1]         # shape: (n_assets,) 目标期间终止价格
```

**关键设计决策**：
- `V` 在 `make_psd` 之前从 HY 协方差矩阵的对角线提取（PSD 修正会改变对角值）。
- X 特征使用 log-return（outright）或差分收益（spread）。
- bid/ask size 特征使用 `log(size + 1)` 变换以压缩量纲。

#### 关键参数

| 参数 | 默认值 | 含义 |
|---|---|---|
| `bar_size` | `5min` | Bar 聚合粒度 |
| `window_size` | 2040 | 输入窗口长度（bar 数量）。默认 = 2040 bars × 5min = 7天 |
| `stride` | 102 | 滑动步长（5min × 102 = ~8.5小时） |
| `target_horizon` | 102 | 目标预测期长度（同 stride，~8.5小时） |

---

### 2.3 HayashiYoshidaEstimator — 协方差估计器

**文件**：`src/artic_lake/data/processor.py`

#### 为什么需要 Hayashi-Yoshida 估计器？

LME（伦敦金属交易所）的 tick 数据是**异步的**：不同合约不在同一时刻发生交易。传统的 Pearson 协方差/相关性依赖同步采样，会严重低估高频数据中的真实相关性（Epps效应）。

Hayashi-Yoshida（HY）估计器专为异步数据设计：对资产 i 和 j，

$$\hat{\sigma}_{ij}^{HY} = \sum_{k} \sum_{l} r_i^k \cdot r_j^l \cdot \mathbf{1}\{[s_i^k, e_i^k] \cap [s_j^l, e_j^l] \neq \emptyset\}$$

即：只要两个 tick 的时间区间有**重叠**，就贡献一个协方差项。

#### 实现方式

代码使用 **Numba JIT + 并行加速**（`@njit(parallel=True, fastmath=True)`）：

1. 将每个资产的 tick 区间和收益率预分配为连续 numpy 内存块（`starts, ends, returns, lengths` 矩阵）。
2. 用 `searchsorted` 快速找到重叠区间，避免 O(n²) 暴力扫描。
3. `prange` 并行化外层资产循环，充分利用多核 CPU。

#### PSD 修正

HY 估计器计算得到的协方差矩阵理论上是半正定的，但由于数值误差可能出现负特征值。代码通过以下方式修正：

```python
def make_psd(cov_mat, rel_epsilon=1e-8):
    eigenvalues, eigenvectors = np.linalg.eigh(cov_mat)
    abs_epsilon = max(eigenvalues.max(), 1e-16) * rel_epsilon
    eigenvalues = np.maximum(eigenvalues, abs_epsilon)   # 截断负特征值
    return eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
```

使用**相对 epsilon**（而非固定绝对值）避免了对低方差矩阵的过度正则化，这是之前一个已修复的 bug。

#### 相关矩阵转换

```python
corr = D_inv @ cov @ D_inv    # D_inv = diag(1/σ)
corr = clip(corr, -1, 1)
fill_diagonal(corr, 1.0)       # 先 clip 再强制对角为 1（顺序很重要）
```

---

### 2.4 CacheManager — 磁盘缓存层

**文件**：`src/artic_lake/data/cache_manager.py`

#### 核心机制

HY 矩阵计算非常耗时（对于 15 个资产的窗口，每个样本需要 O(n² × ticks) 操作），因此缓存是必需的。

缓存键（stream key）由以下参数的哈希决定：
```
data_path | start | end | assets | bar_size | window_size | target_horizon | stride
```

缓存结构：
```
.cache/{stream_key}/
    chunk_00000.npz    ← 包含 X, Y, V, PS, PE, T 六个数组
    chunk_00001.npz
    ...
    _COMPLETE          ← 完整处理完成的标志文件
```

#### 断点续传

如果上次运行中断（没有 `_COMPLETE` 标志），下次运行时会：
1. 先读出所有已缓存的 chunk。
2. 记录最后一个已缓存样本的时间戳 `last_yielded_time`。
3. 从流中快速跳过已处理的 chunk（通过时间戳比较），从断点继续写盘。

#### 原子写入

使用临时文件 + `os.replace()` 保证写入的原子性，避免进程中断时产生损坏的 `.npz` 文件。

---

### 2.5 Dataset & DataLoader — PyTorch接入层

**文件**：`src/artic_lake/data/dataset.py`

#### 两种 Dataset

| 类名 | 继承 | 适用场景 |
|---|---|---|
| `CorrelationDataset` | `Dataset` | 小数据集，全量加载到内存 |
| `StreamingCorrelationDataset` | `IterableDataset` | 大数据集，流式读取 |

`StreamingCorrelationDataset` 接受一个 **factory callable**（而非 iterator 本身），这样每个 epoch 都能创建新的迭代器，支持多 epoch 训练（缓存完成后直接读 .npz）。

内置时间顺序强制检查：跳过时间戳倒退的样本，并记录跳过数量。

#### DataLoader 工厂：`create_time_split_dataloaders()`

创建 train / val / test 三个 DataLoader：

- **时间切分**（非随机打乱）：保证 val 在 train 之后，test 在 val 之后，避免数据泄漏。
- `n_splits=1` 时：取 train 窗口后 10% 作为 val。
- `n_splits>1` 时：walk-forward 交叉验证，按 `fold_idx` 选择 fold。
- **强制 `num_workers=0`**：流式数据集不支持多进程，多 worker 会导致缓存损坏和时间乱序。

---

## 3. 数据流水线：现存问题

### 3.1 目标期间价格提取的精度问题

```python
P_start_data.append(mid_prices_arr[t])            # bar 级别的价格
P_end_data.append(mid_prices_arr[t + self.target_horizon - 1])
```

`P_start` 和 `P_end` 来自 bar 聚合后的价格（每 5 分钟最后一笔 tick），而 HY 协方差是用完整 tick 数据计算的。**两者的时间粒度不一致**：bar 价格是点估计，而 HY 窗口覆盖整个目标期间的全部 tick。在回测中，真实 P&L 是用这两个价格点计算的，可能与 HY 期间实际发生的价格路径不完全对应。

### 3.2 价格单位转换的注释缺失

回测中有：
```python
PRICE_SCALE = 1e9
p_start = batch_ps[i].cpu().numpy() / PRICE_SCALE
```

注释说明价格以 nano-USD/tonne 存储，但 Arrow 原始数据中 `bestBid` 列是否真的以 nano-USD 存储，并没有在 fetcher 层做任何转换或校验。如果将来数据源格式改变（或新接入其他数据），这个隐含假设会悄无声息地出错。

### 3.3 价差合约的收益率定义不统一

处理器中，spread 使用差分收益（`(p2-p1)/(|p1|+ε)`），而 outright 使用对数收益（`log(p2/p1)`）。回测中 `actual_return` 也区分了两种合约，逻辑一致，但**HY 估计器返回的 `V` 向量（波动率）同样区分了两种计算方式**，而这个 `V` 后来与 `D_real`（真实价格波动率）相乘用于组合优化。两种收益率的量纲不同，混合使用时需要特别小心，**目前代码没有做量纲一致性检查**。

### 3.4 CacheManager 的缓存键不包含 `max_tenors`

`CacheManager.make_stream_key()` 的参数中包含 `assets` 列表，间接隐含了资产选择，但若只改变 `max_tenors` 而不改变最终使用的 `available_assets`，缓存键不会变化。这是一个非关键但潜在的混淆点。

### 3.5 流水线 buffer 的 remainder 使用 `ffill` 后的数据

```python
remainder_price = filled_prices.iloc[keep_start_idx:].copy()  # filled_prices 已经 ffill
```

下一个 chunk 的前缀是 ffill 过的价格，意味着窗口边界处的收益率计算可能基于"人工"填充的价格，而非真实最后成交价。这在非流动合约较多时（LME 部分远月合约）会引入微小的偏差。

### 3.6 Arrow 文件索引缺乏版本控制

`_build_file_index()` 在文件路径下缓存 JSON 索引，但如果 arrow 文件内容更新（而文件名不变），索引不会自动刷新（只有 `force_refresh=True` 才会重建）。这在数据更新场景下可能导致使用过时的时间范围索引。

### 3.7 `iter_process` 末尾 buffer 被静默丢弃

```python
if price_buffer and accumulated_price_len > 0:
    logger.warning("iter_process: %d bar rows remain in the buffer ...")
```

末尾不足 `window_size + target_horizon` 的数据被无条件丢弃，仅记录一条 warning。对于较短的测试集，这可能丢失最后数天的数据，造成测试集尾部不完整。

---

## 4. 数据流水线：改进建议

### 4.1 在 Fetcher 层统一处理价格单位

在 `ArrowDataFetcher.iter_raw_data()` 中增加一个可配置的 `price_scale` 参数，读取时就将价格转换为 USD/tonne，消除回测中的 `PRICE_SCALE = 1e9` 魔法数字：

```python
# 在 fetcher 层做转换
df["bestBid"] = df["bestBid"].astype(float) / price_scale
df["bestOffer"] = df["bestOffer"].astype(float) / price_scale
```

### 4.2 目标期间价格使用 tick 精确起止价

替代使用 bar 聚合价格，可以在 `process_data` 中直接从 `tick_df` 里提取目标期间第一笔和最后一笔 tick 价格，与 HY 计算的时间窗口完全对齐：

```python
# 在 tick 数据中直接找目标期间的首尾价格
target_ticks = tick_df[(tick_times >= target_start) & (tick_times <= target_end)]
p_start = first_tick_price(target_ticks, asset_cols)
p_end   = last_tick_price(target_ticks, asset_cols)
```

### 4.3 增加量纲一致性断言

在 `process_data` 的出口处加一个轻量级的 sanity check：
```python
assert np.all(np.isfinite(V_data[-1])), "V contains inf/nan"
assert V_data[-1].min() > 0, "V contains non-positive volatility"
assert np.allclose(np.diag(Y_data[-1]), 1.0, atol=1e-4), "HY corr diagonal != 1"
```

### 4.4 Arrow 文件索引增加 mtime 校验

类似 `peek_available_assets()` 中对 mtime 的处理方式，在 `_build_file_index()` 中也加入文件 mtime 签名，使索引在文件更新时自动失效。

### 4.5 支持并行 HY 计算

当前 `process_data` 是单线程串行处理每个时间步的 HY 矩阵。可以用 `multiprocessing.Pool` 或 `joblib.Parallel` 并行化：

```python
from joblib import Parallel, delayed

hy_results = Parallel(n_jobs=-1)(
    delayed(compute_hy_for_window)(t, tick_times, tick_assets, tick_prices, asset_cols, ...)
    for t in valid_t_indices
)
```

### 4.6 末尾 buffer 的优雅处理

对于末尾剩余的数据，如果剩余长度 ≥ `window_size + 1`（至少能形成一个样本），可以放宽 `target_horizon`，用实际剩余长度生成最后几个样本，而不是全部丢弃。

### 4.7 数据质量报告

在每次数据处理完成后输出一份简短的数据质量摘要：
- 各资产 tick 数量及缺失率
- bar 填充率（ffill 触发的比例）
- HY 矩阵中出现负特征值的比例（PSD 修正频率）

---

## 5. 回测系统

### 5.1 核心原理：Markowitz 最小方差组合

**文件**：`scripts/backtest_portfolio.py`, `scripts/utils.py`

回测的核心任务是评估不同**协方差矩阵预测模型**在**全局最小方差（Global Minimum Variance, GMV）组合优化**中的实际表现。

**理论基础**：

给定预测协方差矩阵 $\hat{\Sigma}$，GMV 组合的最优权重为：

$$w^* = \frac{\hat{\Sigma}^{-1} \mathbf{1}}{\mathbf{1}^\top \hat{\Sigma}^{-1} \mathbf{1}}$$

其中 $\mathbf{1}$ 是全 1 向量，约束条件为 $\sum_i w_i = 1$（允许卖空）。

**组合方差（实现风险）**：

$$\sigma^2_p = w^{*\top} \Sigma^{true} w^*$$

用的是**真实协方差矩阵**（由测试期 HY 估计），而非预测值。这样可以公平比较不同模型的预测质量：越好的协方差预测，得到的权重在真实协方差下的实现方差越低。

**真实价格 P&L**：

```
actual_return[i] = (p_end[i] - p_start[i]) / p_start[i]    # outright 合约
actual_return[i] = (p_end[i] - p_start[i]) / (|p_start[i]| + ε)  # spread 合约
```

P&L 使用以 USD/tonne 计的真实价格，协方差矩阵也被转换为真实价格单位：
$$\Sigma^{real} = D \cdot \Sigma^{corr} \cdot D$$

其中 $D = \text{diag}(\sigma_i \cdot p_i^{start})$（波动率 × 价格），量纲为 $(USD/tonne)^2$。

---

### 5.2 参与对比的策略与模型

#### 神经网络模型（需要预训练checkpoint）

| 模型名 | 类 | 描述 |
|---|---|---|
| `GraphFactorTransformer` | `GraphFactorTransformer` | **主模型**，图结构 + 因子分解 + Transformer，同时建模 metal-tenor 依赖关系 |
| `GraphTransformer` | `GraphTransformer` | 图结构 Transformer，无因子分解 |
| `Transformer` | `TimeSeriesTransformer` | 标准时序 Transformer，无图结构 |
| `SimpleNN` | `SimpleNN` | 简单 MLP 基准，encoder → 相关矩阵 |
| `NeuralCov` | `NeuralCovPredictor` | 专门针对协方差预测设计的神经网络 |

#### 经典基线模型（无需 checkpoint，运行时拟合）

| 模型名 | 类 | 描述 |
|---|---|---|
| `EWMA` | `EWMABaseline` | 指数加权移动平均，α=0.94（RiskMetrics 默认值） |
| `DCC-GARCH` | `DCCGARCHBaseline` | 动态条件相关 GARCH，在训练集上拟合 |
| `HAR-DRD` | `HARDRDBaseline` | 异质自回归（HAR）模型，三个窗口（短=102, 中=510, 长=2040） |
| `VHAR` | `VHARBaseline` | 向量 HAR，多资产版本，三个窗口 |
| `MLE` | `MLEBaseline` | 最大似然估计（样本协方差矩阵） |
| `LS` | `LSBaseline` | Ledoit-Wolf 线性收缩估计量 |
| `QIS` | `QISBaseline` | 非线性收缩（Quadratic Inverse Shrinkage） |
| `HistAvg` | `HistoricalAverageBaseline` | **历史平均基线**，用训练集中所有 HY 矩阵的均值 |
| `OracleAvg` | `AverageOracleBaseline` | **Oracle 上界**，用测试集所有真实 HY 矩阵的均值（不可实际使用，仅作理论上界） |

#### 参考策略（不预测协方差，仅作比较基准）

| 策略名 | 描述 |
|---|---|
| `ground_truth` | 使用**真实** HY 协方差矩阵优化，理论下界风险 |
| `equal_weight` | 等权分配（1/N 策略），不做协方差优化 |

---

### 5.3 完整回测流程

```
Step 1: 数据加载
   ├── 训练集 DataLoader (用于拟合 baseline 模型)
   └── 测试集 DataLoader (用于推断和评估)

Step 2: 基线模型训练
   ├── DCC-GARCH / HAR-DRD / VHAR: 从训练集提取连续收益率序列，调用 .fit()
   ├── HistoricalAverageBaseline: 遍历训练集 DataLoader，计算 HY 矩阵均值
   └── OracleAvg (作弊): 遍历测试集 DataLoader，计算真实 HY 矩阵均值

Step 3: 测试集逐样本推断
   for each (x, y, v, p_start, p_end) in test_loader:
       │
       ├── true_corr_mat = y (HY 相关矩阵，来自 DataLoader)
       ├── price_vol = v * p_start (真实价格波动率)
       ├── true_cov_real = D_real @ true_corr_mat @ D_real
       │
       ├── ground_truth weights = GMV(true_cov_real)
       ├── equal weights = 1/N
       │
       └── for each model:
               pred_corr = model.predict(x)             # 预测相关矩阵
               pred_cov_real = D_real @ pred_corr @ D_real
               w_model = GMV(pred_cov_real)             # 基于预测值优化权重
               
               # 评估：用真实协方差衡量权重质量
               realized_var = w_model.T @ true_cov_real @ w_model
               realized_ret = w_model.T @ actual_return
               
               frob_err = ||pred_corr - true_corr||_F    # 矩阵预测误差
               rmse_err = RMSE(off-diagonal elements)

Step 4: 汇总打印结果表
Step 5: 生成可视化图表
```

---

### 5.4 评估指标

| 指标 | 含义 | 越小/越大越好？ |
|---|---|---|
| **Mean Realized Variance** | 组合的真实实现方差（风险）均值 | 越小越好 |
| **Mean Portfolio Return** | 组合真实收益率均值（纯 long/short，无手续费） | 越大越好 |
| **Frobenius Error** | 预测相关矩阵与真实 HY 相关矩阵的 Frobenius 范数误差 | 越小越好 |
| **RMSE Error** | 非对角元素的均方根误差 | 越小越好 |

---

### 5.5 可视化输出

所有图表输出到 `data_metals/` 目录：

| 函数 | 输出内容 |
|---|---|
| `plot_error_metrics()` | 各模型的 Frobenius/RMSE 误差时序图和箱线图 |
| `plot_returns_and_variance()` | 各策略的累计收益、实现方差时序图 |
| `plot_portfolio_weights()` | 各模型权重随时间的变化（资产分配演变） |
| `plot_extra_analytics()` | 风险-收益散点图、最大回撤、Sharpe ratio 对比 |
| `generate_paired_heatmaps()` | 真实 vs 预测相关矩阵的并排热力图（支持 GIF 动画） |
| `generate_k_min_bar_charts()` | 测试集期间各资产的 K 分钟 OHLC 价格图 |
| `analyze_matrix_activity()` | 真实 HY 矩阵的活跃度分析（哪些时间段相关性变化最大） |

---

## 6. 回测系统：现存问题

### 6.1 回测训练集与测试集存在时间跳跃

```python
BACKTEST_TRAIN_START = "2025-01-01"
BACKTEST_TRAIN_END   = "2025-03-05"   # 训练集结束
BACKTEST_TEST_START  = "2025-10-02"   # 测试集开始（跳过了7个月！）
BACKTEST_TEST_END    = "2025-11-22"
```

训练集和测试集之间有约 **7 个月的空白**。这意味着：
- DCC-GARCH / HAR-DRD 等时序模型的状态（如 GARCH 的 variance path）在 7 个月的 gap 之后已经完全失效，但代码直接用训练集末尾的状态开始预测测试集。
- HistoricalAverage 用 1-3 月的均值预测 10-11 月的相关矩阵，可能存在季节性偏差。

### 6.2 没有无空仓约束（允许任意杠杆）

`get_min_variance_weights()` 基于解析解，允许权重为负（即卖空）和权重绝对值超过 1（即杠杆）。代码中有一个**后验 guard**：

```python
if np.max(np.abs(weights)) > 5.0:
    # 用 ridge 正则化重新求解
```

但 5x 杠杆的阈值非常宽松，在实际 LME 操作中不合理。回测的权重没有做任何约束（如 long-only、杠杆上限等），导致报告的收益率和方差可能包含极端杠杆情形，不具有实际可操作性。

### 6.3 没有交易成本

回测完全忽略：
- **买卖价差（bid-ask spread）**：使用中间价，实际成交需穿越买卖价差。
- **手续费**：LME 的场内/场外交易均有手续费。
- **滑点**：尤其在非流动远月合约中，下单会导致显著的价格冲击。

这使得报告的收益率偏于乐观，尤其对换仓频繁的策略（如 HAR-DRD）偏差更大。

### 6.4 训练 baseline 时存在数据泄漏风险（OracleAvg）

```python
elif isinstance(model, AverageOracleBaseline):
    model.fit_oracle(test_loader)   # 用测试集拟合！
```

`OracleAvg` 被明确标记为"theoretical upper bound"，但它在回测流程中与其他模型平起平坐，可能被误解为可复现的策略。更好的做法是将其单独隔离，或在打印时加更显眼的警告。

### 6.5 基线模型拟合使用粗粒度数据

DCC-GARCH / HAR-DRD / VHAR 的 `fit()` 使用从 `processor._raw_to_bars_and_ticks()` 提取的 bar 级收益率（5分钟），而不是 tick 级别数据。这与它们的理论假设（通常是日频或更高频的连续时间序列）可能不完全吻合，且收益率序列中可能含有大量因 ffill 产生的零收益，使模型拟合偏差。

### 6.6 NaN 传播未完全防守

```python
p_start = np.where(nan_start_mask, 1.0, p_start)
```

当 `p_start` 为 NaN（流动性不足，该合约无成交），强制设为 1.0 并将收益置零，但这隐含假设了"该资产在目标期间无价格变化"，实际上只是缺数据。这些资产的权重不应该参与 GMV 优化，而应该被剔除或单独处理。

### 6.7 Sharpe ratio 计算未考虑无风险利率

`plot_extra_analytics()` 中的 Sharpe ratio 很可能是用原始收益除以收益率标准差，没有扣除无风险利率。在利率较高的市场环境（2025年）中，这会高估 Sharpe ratio。

---

## 7. 回测系统：改进建议

### 7.1 修复训练集-测试集时间跳跃

要么缩短 gap（使用更靠近训练集结束的测试集），要么在 gap 期间对时序模型做**状态更新**（用 gap 期间的数据 warm up，但不纳入测试集评估）：

```python
# 对时序 baseline 在 gap 期间做 walk-forward 更新
gap_loader = build_pipeline(BACKTEST_TRAIN_END, BACKTEST_TEST_START)
for model in [dcc_garch, har_drd, vhar]:
    model.update(gap_loader)  # 滚动窗口更新
```

### 7.2 引入组合约束

在 `get_min_variance_weights()` 中增加约束参数，支持：
- **Long-only**：`w_i ≥ 0`（用 quadprog 或 cvxpy 求解）
- **杠杆上限**：`||w||_1 ≤ L`
- **单资产上限**：`|w_i| ≤ w_max`

```python
import cvxpy as cp

def get_constrained_min_var_weights(cov, long_only=True, max_leverage=2.0):
    n = cov.shape[0]
    w = cp.Variable(n)
    objective = cp.Minimize(cp.quad_form(w, cov))
    constraints = [cp.sum(w) == 1, cp.norm1(w) <= max_leverage]
    if long_only:
        constraints.append(w >= 0)
    prob = cp.Problem(objective, constraints)
    prob.solve()
    return w.value
```

### 7.3 加入交易成本模拟

引入一个简单的交易成本模型：

```python
turnover = np.sum(np.abs(w_new - w_prev))   # 换仓率
transaction_cost = turnover * spread_estimate / 2  # 估计买卖价差成本
adjusted_return = gross_return - transaction_cost
```

哪怕使用粗略的固定成本估计（如 2 basis points），也比完全不计入要准确得多。

### 7.4 OracleAvg 单独隔离

将 OracleAvg 从主回测循环中分离出来，只在汇总报告中输出，并加上明显的警告：

```python
# 单独打印 Oracle，不混入主循环
print("\n[理论上界 - 不可复现] OracleAvg:")
print(f"  Mean Var: {oracle_var:.6e}, Mean Ret: {oracle_ret:.6e}")
```

### 7.5 增加统计显著性检验

目前只报告均值，没有检验不同模型之间的差异是否在统计上显著。可以加入 **Diebold-Mariano 检验**（比较预测误差序列）或 **bootstrapped t-test**（比较实现方差序列）：

```python
from scipy import stats

# 检验 GraphFactorTransformer 的 Frobenius 误差是否显著低于 EWMA
t_stat, p_val = stats.ttest_rel(
    metrics["GraphFactorTransformer"]["frob_err"],
    metrics["EWMA"]["frob_err"]
)
print(f"GraphFactor vs EWMA: t={t_stat:.3f}, p={p_val:.4f}")
```

### 7.6 滚动窗口回测

当前是**单次**训练-测试分割。更严谨的评估应该是滚动窗口（walk-forward）：

```
[Train 1] → Test 1 → [Train 1+2] → Test 2 → ... → [Train 1..K] → Test K
```

这样可以评估模型在不同市场状态下的稳健性，而不只是一个特定测试窗口的表现。

### 7.7 NaN 资产的动态剔除

在每个测试样本中，动态检测 NaN 资产并将其排除出当期组合优化：

```python
valid_mask = ~np.isnan(p_start) & ~np.isnan(p_end)
if valid_mask.sum() < 2:
    continue  # 资产太少，跳过

sub_cov = pred_cov_real[np.ix_(valid_mask, valid_mask)]
sub_w = get_min_variance_weights(sub_cov)
w_full = np.zeros(n_assets)
w_full[valid_mask] = sub_w
```

这样既保持了组合的合理性，也避免了"将缺失数据强制当作零收益"的假设。

---

*文档生成时间：2026-05-01。如代码有更新，请及时同步本文档。*
