# 在 Colab 上分批生成 ArticLake 缓存

一次预处理生成训练、验证、测试三个分区。准备好后，四个训练和回测入口只读缓存，不再访问原始行情。每根 bar 的特征只写一次，加载时按需切出滑动窗口。

## 1. 准备代码和数据

在 Colab 打开一个新笔记本，挂载 Drive。把包含 `scripts/prepare_cache.py` 的代码放到本地工作目录。以下示例假设已经有仓库读取权限。私有仓库也可以将该分支的源代码压缩包上传到 Colab 并解压，跳过克隆步骤。

```python
from google.colab import drive
drive.mount("/content/drive")
```

```python
%cd /content
!git clone --branch feature/compact-arrow-cache --single-branch https://github.com/CHSTROKIN/ArticLake_Covar.git
%cd /content/ArticLake_Covar
%pip install -q -e .
```

若使用本地 WSL，在这个分支的仓库根目录运行 `conda activate artic_lake_env`。多个工作目录共用一个 Conda 环境时，运行 `export PYTHONPATH="$PWD/src:$PWD/scripts"`，确保导入的是当前分支。

- 输入为 Arrow IPC 文件。目录参数仅匹配直接子文件，也可以传带引号的 glob。
- 日期范围左闭右开。文件名以 `_YYYYMMDD.arrow` 结尾时，程序按该日期索引单日文件。其他文件会先扫描 time 列。文件和记录批次应按时间先后排列，同日文件按文件名排序。
- 所需列包括 time、symbol、contract、bestBid、bestOffer、bestBidSize、bestOfferSize。十档数据还需第 2 至 10 档的 bidPrc、offerPrc、bidSize、offerSize 列，列名例如 `bidPrc_level_2`。只有一档可用时指定 `--n_levels 1`。
- 只在授权允许的环境中处理数据。请勿把行情、缓存、权重或访问令牌提交到 Git。

## 2. 先测小区间

将下列路径和日期替换成自己的数据。先用覆盖三个分区的连续交易日，检查样本数、耗时和缓存容量。示例使用短窗口和一档行情，正式测吞吐时请切换到实验实际需要的档数。

```python
RAW = "/content/drive/MyDrive/ArticLake/raw"
CACHE = "/content/drive/MyDrive/ArticLake/cache/pilot"
STAGE = "/content/arrow-stage"

!python scripts/prepare_cache.py --arrow_path "{RAW}" --output "{CACHE}" --stage_dir "{STAGE}" \
    --train_start 2025-03-03 --train_end 2025-03-07 --test_start 2025-03-10 --test_end 2025-03-12 \
    --n_splits 2 --fold_idx -1 --bar_size 5min --n_levels 1 \
    --window_size 48 --stride 12 --target_size 12 --shard_bars 144 --chunk_rows 100000
```

- `--stage_dir` 每次只临时复制一个输入文件，用完自动清理。原始数据已经在本地时可以省略。Drive 读取和写入仍需传输数据。
- `--chunk_rows` 控制 Arrow 扫描批次，默认 250000。它不是内存上限。程序还保留一个分片及预测期所需的 tick、报价和 HY 工作数组。内存紧张时先减小 `--chunk_rows` 和 `--shard_bars`。
- 缓存目录应独立、持久化，且一次只有一个写入进程。中断后用相同参数重跑。程序校验已提交分片，从损坏或缺失的位置续算。最后一个未提交的分片会重算。不要直接删除源文件。
- 生成时会核对源文件绝对路径、大小、修改时间、资产顺序和参数。变更数据版本或实验切分后换一个新的输出目录。即使仅改变文件路径也会影响续算。

## 3. 全量配置与校验

默认窗口 2040、步长 102、预测期 102、深度 10、每片 288 根 bar。各分区需要足够的有效历史和未来行情。单折模式 `--n_splits 1` 留出训练区间末尾 10% 用于验证。多折模式每次只准备指定的一折。

```python
CACHE = "/content/drive/MyDrive/ArticLake/cache/l10-5min-v1"
!python scripts/prepare_cache.py --arrow_path "{RAW}" --output "{CACHE}" --stage_dir "{STAGE}" \
    --train_start 2025-03-29 --train_end 2025-12-01 --test_start 2025-12-02 --test_end 2026-03-01
!python scripts/prepare_cache.py --output "{CACHE}" --verify_only
```

完整缓存可以复制到新路径，离线校验不依赖原始文件。多轮训练前，如果本地空间充足，可把压缩分片复制到 `/content` 加快读取。每次使用新的本地目录，避免混入其他实验的分片。

```python
from pathlib import Path
from shutil import copytree, disk_usage
print("本地剩余 GiB", disk_usage("/content").free / 2**30)
print("缓存 GiB", sum(p.stat().st_size for p in Path(CACHE).glob("*.npz")) / 2**30)
# 可选，确认能放下后执行
# CACHE = str(copytree(CACHE, "/content/prepared-l10"))
```

## 4. 训练和回测

使用 `--prepared_cache` 时默认读取清单中的日期、折号、bar 大小、档数、历史窗口、步长和预测期。旧参数 `--cache_dir` 仅指定原流式管道的临时缓存位置。

```python
WEIGHTS = "/content/drive/MyDrive/ArticLake/weights/experiment-01"
!python scripts/train.py --prepared_cache "{CACHE}" --checkpoint_dir "{WEIGHTS}" \
    --model GraphTransformerJoint --batch_size 2 --epochs 1 --no-wandb --no-plot
!python scripts/train_variance.py --prepared_cache "{CACHE}" --checkpoint_dir "{WEIGHTS}" \
    --batch_size 2 --epochs 1 --no-wandb
!python scripts/backtest_variance.py --prepared_cache "{CACHE}" --vol_modes historical
```

选择本次实验生成的最佳权重。下例要求目录中只有一个匹配文件。完整统计检验需足够多的测试样本，短区间先跳过。

```python
best, = Path(WEIGHTS).glob("GraphTransformerJoint*_best.pt")
!python scripts/backtest_portfolio.py --prepared_cache "{CACHE}" \
    --checkpoint_graph_transformer_joint "{best}" --stat_backend python --skip_stat_tests
```

学习率、batch 大小、epoch 数和损失权重不会改变数据缓存。允许更换历史窗口和步长，条件是新步长为原步长的整数倍，且新旧窗口之差也是原步长的整数倍。例如原窗口 2040、步长 102 时，可换为 1020、204。更换目标期限、bar 大小、档数、资产顺序或切分需要重新生成。更换窗口后需确认模型权重与新输入兼容。

缓存包含预处理结果。模型预测、组合权重和统计结果仍在回测时计算。缓存模式的传统模型拟合使用 train 分区，不包含验证期。对比旧回测时请统一训练范围。不要用测试结果反复选参。
