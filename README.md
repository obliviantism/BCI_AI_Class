# BCI_AI_Class

## 项目导航

本项目使用 AJILE12 的三个记录，分别为 `sub-01_ses-3`、`sub-01_ses-4` 和 `sub-02_ses-3`。

| 目录 | 用途 |
|---|---|
| `data/raw/` | 原始 NWB 文件，保留下载时的文件名，仅在本地存放 |
| `data/processed/` | 已核对的 [sub-01_ses-3 动作事件表](data/processed/sub-01_ses-3_reaches.csv) 和后续预处理数据。新增文件建议带上被试和 session 编号 |
| `codes/` | 项目脚本，包括 NWB 检查和仪表盘依赖构建 |
| `external/ajile12-nwb-data/` | AJILE12 配套代码、示例 notebook 和仪表盘 |
| `docs/` | 课程指南在 [course](docs/course/)，提案在 [proposal](docs/proposal/)，论文和文献表在 [references](docs/references/) |
| `outputs/` | 本地实验结果。建议按实验名分目录存放指标、图和模型权重 |

### 脚本导航

在项目根目录运行下列入口。每一步的环境、前置条件和完整命令见后文。

| 阶段 | 主要脚本 |
|---|---|
| 数据准备 | `inspectNwb.py` → `verifyEvents.py` → `matchRest.py` → `windows.py` |
| 共享模型 | `ecog.py` 定义 EEGNet 和 IND |
| 1 · 运动识别 | `detectionBaselines.py` → `detectionTrain.py` → `detectionReport.py` |
| 2 · 提前预测 | `anticipationTrain.py`，腕速与标签打乱对照分别用 `anticipationPose.py` 和 `anticipationShuffle.py` |
| 3 · 频率消融 | `ablationTrain.py` → `ablationCheck.py` → `ablationReport.py` |
| 双日复验 | `run.py` 运行实验，`compare.py` 比较训练规模，`figures.py` 绘制默认双日结果图 |

## 快速检查

在项目根目录使用已配置的 Python 3.11 环境运行以下命令。依赖版本见 [requirements-ajile.txt](requirements-ajile.txt)。

```bash
conda activate ajile
python -m pip install -r requirements-ajile.txt
python codes/inspectNwb.py
```

脚本默认只读打开 `sub-01_ses-3`，打印信号形状、采样率和动作事件。使用 [离线仪表盘](external/ajile12-nwb-data/offline_dashboard.ipynb) 时，将工作目录设为该 notebook 所在目录。

## 第二步：核对电极与事件时间戳

在 `ajile` 环境中运行 `python codes/verifyEvents.py`。脚本只读打开三份 NWB，全部通过后重新生成以下四张表。索引均从 0 开始。

| 表 | 后续用法 |
|---|---|
| [summary.csv](data/processed/step2/summary.csv) | 每日核对结果。`exact_ms` 为两表起点在毫秒精度下一致的条数，`changed_k` 为改用 ReachEvents 会改变 ECoG 边界的条数。各风险列按事件计数，可重叠。 |
| [electrodes.csv](data/processed/step2/electrodes.csv) | 通过 ElectricalSeries 的区域引用逐列查询电极表。`good` 沿用发布标记，`signal_col` 才是信号列号。 |
| [channels64.csv](data/processed/step2/channels64.csv) | 按 session 筛选并依 input_index 排序。训练日取最先出现的 64 个 good 通道，跨日核验 ID、组和坐标。跨被试先镜像 x，再最小化一对一配对的欧氏距离总和。表中保留原坐标。读取时先取时间片，再在 NumPy 中按 signal_col 重排。 |
| [events.csv](data/processed/step2/events.csv) | 以 (session, id) 唯一定位原始动作，保留双手标记。所有动作均保留，配对和筛选尚待执行。 |

事件以 `intervals/reaches/start_time` 为准。按原顺序核验腕侧、数量、起止、单调性及 ReachEvents 时间差，容差为 1 ms。已核对本批起点落在整数毫秒上，按 500 Hz 向上取整得到首个不早于决策时刻的 `k_500ms` 等索引。预测取 `data[k-1000:k, :]`，识别取 `data[detection_start:detection_end_excl, :]`。姿态索引 `pose_first_ge` 为首个不早于起点的 30 Hz 帧。

风险标记覆盖 [−3.5, +1) 秒。`prior_reach_overlap` 表示前一动作延伸到历史窗，`blocklist` 列出重叠的受限区间。`nonfinite_values`、`flat_channels`、`all_zero_samples` 分别统计所选 64 通道中的非有限值、整窗恒定通道、全部通道同时为零的时间点。这些检查不涵盖整日信号或姿态质量。构建静止负样本前先划分训练日时间块，按训练折拟合静止阈值。

## NWB 字段说明（sub-01_ses-3）

| 路径或字段 | 作用 | 本文件中的内容或读法 |
|---|---|---|
| **`/acquisition`** | 保存采集信号 | 4 路辅助生理信号和 1 组多通道颅内电信号 |
| `↳ ECGL`、`ECGR` | 左、右心电（ECG） | 各 **500 Hz**。文件里的英文描述误用了眼电通道的描述 |
| `↳ EOGL`、`EOGR` | 左、右眼电（EOG） | 各 **500 Hz**，记录眼球运动相关电位 |
| `↳ ElectricalSeries` | 预处理后的颅内电信号 | `data` 为 **43,200,000 个时间点 × 94 个通道**，`starting_time = 0` 秒，`rate = 500 Hz` |
| `　↳ electrodes` | 将信号列映射到电极表 | 第 `j` 个索引指明 `ElectricalSeries/data` 第 `j` 列对应电极表的哪一行 |
| **`/analysis`** | 保存自定义分析结果 | 空 |
| **`/general`** | 保存设备、电极和受试者信息 | 包含以下 4 项 |
| `↳ devices` | 保存设备对象 | `ECG` 心电、`EOG` 眼电、`GRID` 皮层网格、`LAT` 左前颞、`LID` 左岛叶深部、`LMT` 左内侧颞、`LPT` 左后颞、`LTO` 左颞枕 |
| `↳ extracellular_ephys` | 保存电极组和电极表 | 包含上述 8 个同名电极组。各组的 `device` 指向 `/general/devices` 中的对应对象 |
| `　↳ electrodes` | 逐电极记录元数据 | 包括 `id`、`group_name`、MNI 坐标 `x/y/z`、质量标记 `good`、滤波说明和信号统计量 |
| `↳ subject` | 记录受试者信息 | `subject_id = 01`，`species = Homo sapiens` |
| `↳ session_id` | 记录日编号 | `3`，对应文件名中的 `ses-3` |
| **`/intervals`** | 保存带起止时间的区间 | 有 `epochs` 和 `reaches` 两张表 |
| `↳ epochs` | 记录一段时间内的行为状态 | `id`、`start_time`、`stop_time`、`labels`。标签包括睡眠／休息、看电视、交谈和数据中断等 |
| `↳ reaches` | 记录每次筛选后的腕部动作 | 本文件有 **156 行**。`stop_time − start_time` 得到动作持续时间 |
| `　↳ Reach_magnitude_px`、`Reach_angle_degrees`、`Onset_speed_px_per_sec` | 描述动作幅度、方向和起始速度 | 单位依次为像素、度、像素／秒 |
| `　↳ Speech_ratio` | 估计动作期间的语音活动 | 根据音频计算 |
| `　↳ Bimanual_ratio`、`Bimanual_overlap`、`Bimanual_class` | 描述双腕协同运动 | 分别为植入半球同侧手腕的幅度占比、双腕运动重叠时长（**秒**）、单手（`0`）或双手（`1`）标记 |
| **`/processing`** | 保存处理后的数据 | 本文件包含 `behavior` 模块 |
| `↳ behavior/Position` | 保存上半身关键点轨迹 | 9 条 `SpatialSeries`，对应鼻尖和左右耳、肩、肘、腕 |
| `　↳ <关键点>/data` | 保存每帧的二维位置 | 每个关键点都是 **2,592,000 行 × 2 列**，两列为 `(x, y)`。实际单位是**像素**，文件属性写成了 `meters` |
| `　↳ <关键点>/reference_frame` | 说明坐标参考系 | 本文件填的是 `unknown` |
| `　↳ <关键点>/starting_time` | 给出首帧时间和采样率 | `0` 秒，`rate = 30 Hz`。从 0 计数，第 `i` 行对应 `i / 30` 秒 |
| `↳ behavior/ReachEvents` | 保存腕部动作**起点** | `timestamps` 存起点秒数，`description = r_wrist` 表示右腕 |
| **`/specifications`** | 保存文件内附的类型定义 | 供读取软件识别对象和字段 |
| `↳ core` | NWB 核心规范 | 版本 `2.2.5` |
| `↳ hdmf-common` | 通用数据类型 | 包括表格和表行引用 |
| `↳ hdmf-experimental` | HDMF 实验性类型 | 保存对应的类型定义 |
| `↳ ndx-events` | NWB 事件扩展 | 定义 `ReachEvents` 使用的 `Events` 类型 |
| **`/stimulus`** | 保存实验刺激信息 | 本文件下有两个空组 |
| `↳ presentation` | 保存实际呈现的刺激及其时间 | 空 |
| `↳ templates` | 保存可重复使用的刺激模板 | 空 |
| **`/file_create_date`** | 文件创建及后续修改时间 | 本文件有 1 条时间记录 |
| **`/identifier`** | 文件唯一标识 | UUID |
| **`/session_description`** | 本次记录的文字说明 | `no description` |
| **`/session_start_time`** | 本次记录的起始日期时间 | 发布数据中的日期已去标识化 |
| **`/timestamps_reference_time`** | 文件时间轴上 **0 秒**对应的日期时间 | 本文件中与 `session_start_time` 相同，是事件、区间和信号起始时间的共同参考 |


## 第三步：构建静止负样本

在 ajile 环境中依次运行 `python codes/matchRest.py` 和 `python codes/checkRest.py`。需先生成第二步的事件和通道表。输出为索引清单，读取信号时仍使用原 NWB 和 channels64.csv。

| 文件 | 用途 |
|---|---|
| [samples.csv](data/processed/step3/samples.csv) | 候选方案，fold=0。最终重训 78 对，跨日 33 对，跨被试 13 对。label=1 表示动作，0 表示静止。id 均指配对的原始动作，实际切窗使用 anchor_s 及对应索引。 |
| [samples_cv.csv](data/processed/step3/samples_cv.csv) | 仅训练日。每次先选一个 fold，再用 split 区分 train 和 validation。各折重算阈值和配对，同一事件可能重复出现，禁止与 fold=0 拼接。 |
| [blocks.csv](data/processed/step3/blocks.csv) | 训练日依原始动作数近似均分的五个连续时间块，区间左闭右开，样本两侧另留 1 秒。 |
| [audit.csv](data/processed/step3/audit.csv) 与 [summary.csv](data/processed/step3/summary.csv) | 两种方案的逐事件记录和首个剔除原因统计。rest_frame 是伪起点帧号。pose_or_state 合并缺帧、跳点、睡眠及无效行为标签。 |
| [strict.csv](data/processed/step3/strict.csv) 与 [strict_cv.csv](data/processed/step3/strict_cv.csv) | 文档建议的 P25 速度阈值配合当前质量检查，所有折均为 0 对，保留表头。 |

### 静止判据与限制

用相邻帧二维位移乘 30 计算腕速。剔除无标签、睡眠、Blocklist、非有限轨迹及任一腕单帧位移达到 100 像素的时段。阈值来自训练部分有效清醒帧的双腕合并分布。两份测试记录沿用完整训练日阈值。所有窗口均检查 [−3.5,+1) 秒的 64 通道非有限值、恒定通道和全通道同时置零。

原方案 P25 约为 6.00 像素/秒，训练日没有动作通过起点前静止检查。根据训练日试算，候选方案 p90_span 使用 P90（全训练日 63.53 像素/秒）。动作前 0.5 秒目标腕至少 14/15 帧达标，静止窗双腕各至少 122/135 帧达标。对应静止区间内各腕轨迹包围盒对角线须大于 0 且不超过 15 像素，以排除完全冻结和缓慢漂移。跳点和位置上限为项目启发式假设。P90 允许轻微移动，建议按低运动对照解读。规则选择使用了整个训练日的初步统计，五折验证用于开发。

每 200 ms 搜索伪起点。按原动作时间顺序，在同一记录、小时、时间块和起点行为标签内，选时间最近的合格对照。对照全窗处于同一行为区间，避开全部标注动作和它们的分析窗口。每折独立无放回，负窗互不重叠。正负样本共用 pair_id，识别和六种提前量共用同一份配对。腕部姿态和配对信息仅用于标签与质控，不能混入神经解码输入。

## 第四步：统一 Dataset 和 DataLoader

从项目根目录运行。在 ajile 环境中运行，加载依赖见 [requirements-loader.txt](requirements-loader.txt)。默认使用单进程，本机沙箱禁止启动 torch_shm_manager。允许共享内存的环境可用 `python codes/checkWindows.py --workers 2` 额外检查多进程。

```bash
conda activate ajile
python codes/windows.py  # 可选，预先缓存原始片段
python codes/checkWindows.py
```

```python
from codes.windows import make_loader

train = make_loader("train", fold=1, lag_ms=500, batch_size=32, seed=17)
valid = make_loader("validation", fold=1, lag_ms=500)
batch = next(iter(train))
x, y = batch["x"], batch["y"]
print(x.shape, y.shape)  # [32, 64, 1000], [32]

# 实验 1，识别窗口包含起点后信号
detect = make_loader("train", fold=1, task="detection", lag_ms=None)
# 最终重训及独立评估，固定模型设置后使用
final_train = make_loader("train", fold=0, lag_ms=500)
day = make_loader("cross_day", fold=0, lag_ms=500)
subject = make_loader("cross_subject", fold=0, lag_ms=500)
```

- fold=1–5 仅允许 train / validation。fold=0 使用 samples.csv，跨日与跨被试单独加载。只有 train 打乱顺序，保留不足一个批次的尾批。
- x 为 float32 微伏值，轴顺序为批次、通道、时间。通道按 channels64.csv 中的 input_index 排列。y 为 int64，1 为运动，0 为低运动对照。pair_id、session、anchor_s、start_sample、stop_sample 仅用于追溯，终点不包含在切片内。
- 默认 anticipation，lag_ms 可选 0、250、500、750、1000、1500。0 ms 仍排除动作起点。模型只接收指定窗口的独立副本。所有标准化、频带功率和小波计算留给各模型在切窗后处理。
- 缓存在 outputs/ajile_windows_v1/，每个锚点保存未经变换的 4.5 秒片段，按源文件大小、修改时间和通道列区分版本。可用 cache=False 跳过缓存。请勿直接将缓存片段送入预测模型。
- [loader_checks.csv](data/processed/step4/loader_checks.csv) 按折、划分和任务统计加载结果。测试遍历所有输入，抽查 NWB 切片及决策时刻之后的扰动。该检查仅覆盖加载阶段，尚未验证模型特征、预测概率或上游滤波的因果性。

## 第五步：实验 1 运动识别基线

使用 ajile 环境，依赖见 [requirements-baselines.txt](requirements-baselines.txt)。在项目根目录执行以下命令，将重新训练并覆盖本地 outputs/experiment1/baselines 下的同名结果。

```bash
conda activate ajile
python -W once codes/detectionBaselines.py
python -W once codes/detectionCheck.py
```

以动作或对照起点为零，输入 [−1,+1) 秒 ECoG。每通道去均值并加周期 Hann 窗，计算单侧周期图。按 0.5 Hz 频率间隔积分 [4,8)、[8,13)、[13,30)、[30,70)、[70,150) Hz，功率下限为 1e-12 µV²，取自然对数。按通道优先排列 320 个特征。仅在各训练集拟合 StandardScaler 和分类器，LR 使用 L2、C=1 和 lbfgs，LDA 使用 lsqr 和自动收缩。分类阈值固定为 0.5，AUROC 用连续决策分数计算。

| 模型 | 五折平均 AUROC | 跨日 AUROC | 跨被试 AUROC |
|---|---:|---:|---:|
| LR | 0.827 | 0.758 | 0.473 |
| LDA | 0.841 | 0.774 | 0.503 |

验证折各自拟合静止阈值，合计 74 对，五折等权平均。最终模型在完整训练日 78 对上重新拟合。跨日 33 对来自 9 个有样本的小时，跨被试 13 对来自 6 个小时。按小时整块有放回重采样 2,000 次，两模型共享抽样，报告百分位区间。区间只反映当前记录内的变异。跨被试 LDA 全部判为运动，LR 仅判一个负例。识别窗包含运动后信息，不能据此推断提前预测能力。

- fold_metrics.csv 和 test_metrics.csv 记录各折和独立测试的指标及混淆矩阵。predictions.csv 保留窗口、配对、标签、连续分数、概率和类别。
- shuffle.csv 为训练日按小时整块随机交换配对标签后重新拟合的 100 次五折均值，作为诊断。config.json 记录运行参数。LR.joblib 和 LDA.joblib 包含标准化和分类器，需先调用 features 提取特征。
- detectionCheck.py 检查合成正弦波功率、逐窗预测和小时重采样区间，生成 detection.png。

## 第六步：实验 1 的 EEGNet、IND 和四模型比较

在 ajile 环境中使用 requirements-baselines.txt。先完成第五步，再从项目根目录运行下列命令。训练会覆盖 outputs/experiment1/deep 的同名结果。

```bash
python codes/detectionTrain.py
python codes/detectionReport.py
```

- [ecog.py](codes/ecog.py) 实现 EEGNet-8,2（3,122 参数）与浮点 IND（39,554 参数）。EEGNet 为本项目实现，输入为微伏时域信号，时间核长度 64，深度倍数 2，分离卷积核长度 16，平均池化 4 和 8，dropout 0.25。CPU 加速路径交换线性时空滤波顺序，利用窗口矩计算第一层批归一化统计量，以零填充 FFT 实现时间相关。训练前对比标准实现的输出和参数梯度，评估时用标准卷积重载权重复核。
- IND 参考 BrainDistill §2.3、附录 A.3 和 A.5.3，从头训练，无教师或量化。窗口内逐通道 Z 标准化，5 周期单位能量复 Morlet 小波，中心频率 10、20、40、60、80、100、125 Hz，仅窗口外补零。模平方按 200 ms 分箱，10 × 448 输入投影至 32 维，加可学习位置编码，经过两层单头 ReLU 线性注意力和 128 维前馈层，残差后做 LayerNorm，时间平均后分类。仅最后线性层有偏置。周期数、截断至 ±5σ、单头和归一化位置为项目实现选择。
- [detectionTrain.py](codes/detectionTrain.py) 使用 Adam，学习率 0.003，批量 32，交叉熵，种子 17、29、43。每架构在 1 至 30 轮中选择三种子五折平均 AUROC 最高的最早轮次。EEGNet 选 23 轮，IND 选 27 轮。验证结果用于选轮，不是独立泛化估计。各种子从头在训练日 78 对上重训，固定阈值 0.5。配置、训练曲线、逐窗预测、各折各种子指标和六份权重保存在 outputs/experiment1/deep。
- [detectionReport.py](codes/detectionReport.py) 对照样本编号、标签和窗口边界。输出 outputs/experiment1/comparison.csv 和 comparison.png。按种子分别算指标后等权平均。每次重采样对所有模型和种子使用相同的小时块，再平均种子指标。95% 区间仅反映记录内小时块抽样变化。鉴于测试日已查看基线结果，此处用于课程对比。

| 模型 | 五折平均 AUROC | 跨日 AUROC | 跨日平衡准确率 | 跨被试 AUROC |
|---|---:|---:|---:|---:|
| LR | 0.827 | 0.758 | 69.7% | 0.473 |
| LDA | 0.841 | 0.774 | 69.7% | 0.503 |
| EEGNet | 0.689 | 0.625 | 58.1% | 0.529 |
| IND | 0.761 | 0.730 | 59.1% | 0.663 |

IND 在种子 17 下跨日识别 33 次运动中仅检出 1 次，提示固定阈值的局限。跨被试仅有 13 对且电极为近似匹配，结果只作探索。后续实验需独立训练各提前量，不能用含动作后信号的识别结果代替预测。

## 第七步：实验 2 运动提前预测

使用与实验 1 相同的 ajile 环境及 requirements-baselines.txt。从项目根目录按顺序运行，结果写入 outputs/experiment2，不覆盖实验 1。训练脚本可加 `--lags 500` 单独重跑某个提前量，汇总脚本要求所有提前量均完成。

```bash
python -W once codes/anticipationTrain.py
python -W once codes/anticipationPose.py
python codes/anticipationShuffle.py
python -W once codes/anticipationCheck.py
python codes/anticipationReport.py
```

### 取窗与模型选择

提前量为 0、250、500、750、1000、1500 ms。取决策时刻前 2 秒，右端开区间。0 ms 不含动作起点。所有提前量保持同一组 p90_span 样本和时间分块。每个模型在每个提前量独立拟合。LR、LDA 只在训练部分拟合标准化。EEGNet 和 IND 用 17、29、43 三个种子，分别按五折、三种子的平均验证 AUROC 选择轮数，平局取最早轮次。独立测试时在完整训练日重训，分类阈值固定 0.5。验证结果参与选轮，不能作为独立测试结果。

各提前量目录中 config.json 记录轮数，learning_curves.csv 保存训练曲线，all_predictions.csv 和 all_metrics.csv 保存四模型逐窗预测和分折、分种子指标（含混淆矩阵），seed=0 表示确定性传统模型。checks.csv 记录在固定标签与锚点下，把缓存内从决策边界开始的全部样本替换为随机噪声后的概率变化，以及用标准实现重新加载权重的误差。这项检查覆盖本项目的切窗、特征和推理，无法验证数据发布前的滤波方向。

### 统计与行为对照

- comparison.csv 和 anticipation.png 汇总各提前量表现。测试日按观测到的小时整块有放回抽样 2,000 次，所有模型、种子使用相同小时权重。深度模型先计算各自 AUROC 再平均。区间反映当前记录内的小时抽样差异，不涵盖被试间不确定性。
- primary.csv 对应跨日提前 500 ms 的 IND 减 LR。以小时为单位交换两模型的连续决策分数，每次在三个 IND 种子上共享交换规则，比较平均 AUROC 差的绝对值。报告 1,000 次双侧随机置换（加一校正）及全部 512 种交换的精确结果。其他提前量均作探索性展示。
- pose_metrics.csv 记录独立的腕速 LR。只使用窗口内 60 帧得到的 59 个相邻帧速度，分十段，对每腕每段均速取 log1p。训练日在完整训练集拟合，腕速不进入 ECoG 模型。speed_matched.csv 在原配对内复测已训练模型，要求左右腕各自的两段均速加 1 px/s 后比值均在 [0.5,2]。这是探索性筛选，各提前量保留的样本数会变化。
- shuffle_500ms.csv 和 deep_shuffle_500ms.csv 为训练日标签打乱诊断。同一小时内同步交换配对标签，五折重训，LR 和 LDA 各 100 次，深度模型用种子 17 和已选轮数各 10 次。该检查不替代主要比较的置换检验。

### 本次运行结果

跨日 500 ms 的 33 对样本来自 9 个小时。IND AUROC 0.533（95% 区间 0.422–0.652），LR 0.532（0.418–0.661）。配对差为 +0.0012（−0.0854 至 +0.0902），1,000 次交换双侧 p=0.980，精确 p=0.969。结果不足以支持 IND 提前 500 ms 优于 LR，也不能证明两者等效。仅用腕速的 LR 为 0.607。速度筛选后剩 26 对，IND 0.487，LR 0.516。跨被试仅有 13 对，按探索性结果解读。

六个提前量合计 4,416 条测试预测（含种子重复），未来扰动前后概率最大变化为 0，权重重载复核最大误差小于 1e-7。当前 Mac 上仍出现矩阵乘法 RuntimeWarning，另以逐元素乘积求和复核了 LR 和 LDA 的测试决策分数。500 ms 标签打乱平均五折 AUROC 分别为 LR 0.517、LDA 0.517、EEGNet 0.514、IND 0.499。

## 第八步：实验 3 小波中心频率消融与低频扩展

在实验 2 完成后使用相同环境运行下列命令。需要 outputs/experiment2 各提前量的 config.json、predictions.csv，以及腕速对照 pose_predictions.csv。输出在 outputs/experiment3。

```bash
python codes/ablationTrain.py
python codes/ablationCheck.py
python codes/ablationReport.py
```

每个提前量沿用实验 2 的训练日选轮结果，依次为 16、26、26、20、29、26 轮。不为每种消融重新选轮。完整训练日 78 对，跨日测试 33 对，跨被试测试 13 对。每个条件使用 17、29、43 三个种子从头训练。六个提前量各 15 种配置，共 270 个模型。各子目录保留配置、权重、逐窗概率和指标。

| 条件 | 操作与对比 |
|---|---|
| full、drop 系列 | 448 维。每次在小波功率分箱后，把一个中心频率在所有通道和时间单元上置零，训练及测试一致。removal = 完整模型 AUROC 减去移除后重训的 AUROC。 |
| matched、add 系列 | 576 维。每通道依次放入原七频和 4、6 Hz，对照两槽置零，扩展分别开启 4、6 或两者。gain = 扩展减匹配对照。 |
| edge_add 系列 | 仅对新增低频，在分箱前将每个时间点的功率除以窗口覆盖的小波核能量比例，再重新训练。corrected 表示校正后的增益，edge_change 为同一配置校正前后的差。校正不补充窗外信号。 |

performance.csv 为各条件表现。seed_differences.csv 与 contrasts.csv 给出逐种子差值和均值。各模型、种子和提前量共用 2,000 次小时块抽样，先配对相减，再跨种子平均。95% 区间逐格计算，未做多重比较校正。frequency_removal.png 和 low_frequency.png 为两组主图。speed_matched.csv 是按实验 2 腕速条件筛选测试对后的探索性复测。checks.csv 核验权重、输入槽位、扰动后特征和完整模型参考分数。

跨日提前 500 ms 移除 10 Hz 时，三种子平均 AUROC 从 0.533 降至 0.410，差 +0.122（95% 区间 0.059 至 0.179）。腕速筛选后 26 对从 0.487 降至 0.334。完整模型本身接近随机，这一差异反映当前模型对特征的依赖，不能证明可可靠预测运动。跨日与跨被试的三种低频扩展在所有提前量的未校正增益区间均覆盖零。每格覆盖整个 2 秒输入窗，60 Hz 接近已发布数据的陷波中心。避免从单个格子推断某个瞬间或频带的生理因果作用。

## 扩展复验：双日训练

在原项目根目录使用 ajile 环境。现有结果保存在 outputs/multiday/outputs，原单日输出不变。以下第一条命令只重算比较表和图，第二条会在新目录重新准备数据并训练全部模型，需保留原始 NWB、单日样本表及原实验输出。

```bash
python codes/compare.py
python codes/run.py --out outputs/multiday_repeat
```

- sub-01 ses-3 保留 78 对，ses-5 的 199 次动作中成功配对 132 次，合计 210 对。沿用原训练日的各折速度阈值和 64 通道，两个训练日各按原始事件顺序分五块，同编号块共同验证。ses-7 的 ECoG 仅 27,858,793 点，按标称起点 0 和 500 Hz 换算只到 15.48 小时，最后动作起点为 23.83 小时，未采用未经证实的时间偏移。
- 测试使用原 ses-4 的 33 对和 sub-02 ses-3 的 13 对。新增日期晚于同被试测试日，属于跨日留出复验。测试集已在单日实验中使用，不能作为全新独立验证。样本规模、训练日分布和选定轮数同时变化。
- training_gain.csv 按同一测试样本和种子比较双日减单日 AUROC，识别用 lag_ms=-1，提前预测用真实毫秒数。每次按小时整块配对抽样，共 2,000 次。training_gain.png 展示提前预测；removal_change.png 和 contrast_change.csv 对照消融。所有区间为逐项区间，不校正多重比较。outputs 下文件为本地结果，Git 默认忽略。
- 跨日识别 EEGNet 从 0.625 升至 0.769，IND 从 0.730 升至 0.773。跨日提前 500 ms 时 IND 为 0.479，LR 为 0.511，差值 −0.032（95% 区间 −0.181 至 +0.123）。同一提前量移除 10 Hz 的完整减消融差由 +0.122 变为 −0.043，原方向未复现。提前 1500 ms 的 4 Hz 增益为 +0.089，但模型本身 AUROC 0.579 的区间仍包含 0.5。

### Tokenization 对比

在 ajile 环境中运行 `python codes/tokenComparison.py`。特征提取和 UMAP 使用同一个解释器，依赖实验 1 的 `outputs/experiment1/deep/EEGNet_17.pt`，结果写入 `outputs/tokenComparison/`。
