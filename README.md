# BCI_AI_Class

## 项目导航

本项目使用 AJILE12 的三个记录，分别为 `sub-01_ses-3`、`sub-01_ses-4` 和 `sub-02_ses-3`。

| 目录 | 用途 |
|---|---|
| `data/raw/` | 原始 NWB 文件，保留下载时的文件名，仅在本地存放 |
| `data/processed/` | 已核对的 [sub-01_ses-3 动作事件表](data/processed/sub-01_ses-3_reaches.csv) 和后续预处理数据。新增文件建议带上被试和 session 编号 |
| `scripts/` | 项目脚本，包括 NWB 检查和仪表盘依赖构建 |
| `external/ajile12-nwb-data/` | AJILE12 配套代码、示例 notebook 和仪表盘 |
| `docs/` | 课程指南在 [course](docs/course/)，提案在 [proposal](docs/proposal/)，论文和文献表在 [references](docs/references/) |
| `outputs/` | 本地实验结果。建议按实验名分目录存放指标、图和模型权重 |

## 快速检查

在项目根目录使用已配置的 Python 3.11 环境运行以下命令。依赖版本见 [requirements-ajile.txt](requirements-ajile.txt)。

```bash
conda activate ajile
python scripts/inspect_nwb.py
```

脚本默认只读打开 `sub-01_ses-3`，打印信号形状、采样率和动作事件。使用 [离线仪表盘](external/ajile12-nwb-data/offline_dashboard.ipynb) 时，将工作目录设为该 notebook 所在目录。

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

