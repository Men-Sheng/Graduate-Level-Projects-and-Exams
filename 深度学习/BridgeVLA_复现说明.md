# BridgeVLA 核心定位方法的轻量复现

**研究问题**　给定机器人当前看到的场景、夹爪状态和任务类别，能否通过多视图热图，预测下一关键帧的夹爪三维位置？找到一个粗略位置后，再放大附近的点云，误差能否进一步减小？

本项目复现 [BridgeVLA 论文](https://arxiv.org/abs/2506.07961) 中与空间定位相关的思路，使用 RLBench 三个任务的 120 条仿真示范，独立实现了一个轻量 PyTorch 版本。输入是已经记录的观测，输出是世界坐标系中的 XYZ。实验衡量位置误差，无法由此推算机器人完成任务的成功率。

**交付状态**　数据已经下载并逐文件核对。代码做过 CPU 小样本流程检查和单元测试。未执行正式训练、GPU 性能测试或闭环仿真。压缩包不含训练权重和正式实验分数。examples 中的三张图来自训练集原始观测与示范标签。

## 1　解压与运行

把两个 ZIP 放在同一个空文件夹。在该文件夹打开 Windows PowerShell，依次执行以下命令。代码包内含本文的副本 README.md。

~~~powershell
Expand-Archive -LiteralPath .\BridgeVLA_Code.zip -DestinationPath .
Expand-Archive -LiteralPath .\BridgeVLA_Dataset.zip -DestinationPath .\BridgeVLA-Lite
Set-Location .\BridgeVLA-Lite
Test-Path .\data\manifest.csv
~~~

最后一行应输出 True。若已手动解压，确保目录只有一层 data。也可以在各运行命令后加上 --data "D:\your-folder\data"，指向包含 manifest.csv 和 splits.json 的目录。代码包也可安装为本地项目，安装不会下载模型权重。\n\n```powershell\npython -m pip install -e .\n```

### 准备环境

建议使用独立的 Python 3.11 或 3.12 环境。以下示例假定 python 对应你选定的解释器。若已有虚拟环境，可以跳过创建和激活两行。

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
~~~

准备在 5090D 上训练时，先从 [PyTorch 官方安装选择器](https://pytorch.org/get-started/locally/) 选择 Windows、Pip、Python 和与驱动兼容的 CUDA 构建，在当前环境安装配套的 torch 与 torchvision。只检查 CPU 流程可以直接执行下方命令。若本机禁止运行激活脚本，可把后续命令开头的 python 换成 .\.venv\Scripts\python.exe。

~~~powershell
python -m pip install -r requirements.txt
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__); print('CUDA', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
~~~

交付检查使用 Windows、Python 3.14、torch 2.9.1+cpu、torchvision 0.24.1+cpu、NumPy 2.3.4、Matplotlib 3.10.7 和 PyYAML 6.0.3。项目不需要在线拉取模型权重、安装 RLBench 或启动 CoppeliaSim。

### 先看数据，再确认流程

~~~powershell
python verify_data.py
python preview.py
python audit_data.py
python -m unittest discover -v
python run_experiments.py --smoke --device cpu
~~~

- verify_data.py 检查文件哈希、字段形状、有限值、位置边界与轨迹划分。预期输出 120 条轨迹、640 帧、520 对。
- preview.py 在 runs/preview 生成每个任务的第一条训练示范预览。代码包 examples 已附三张同样的图，双击即可看。上排是四路原图，中排是三张投影视图，下排青色圈标出下一关键帧的示范位置。
- audit_data.py 将训练集相邻关键帧位移写入 runs/audit.csv，便于检查短位移比例。以保持当前位置作为预测时，位移即为误差。
- statistics.py 生成每个任务的 RGB 均值、点云边界、位移统计和划分规模，形成可归档的数据卡片。
- baseline.py 评估当前位姿、工作空间中心和可见点云质心三个不训练基线。它们不读取下一帧目标，只在评估计算误差。
- registry.py 写出实验注册表，给每个主实验和消融分支分配固定名称。
- 单元测试覆盖几何投影、遮挡处理、热图反投影、数据隔离、误差计算和配对比较。
- --smoke 会核对整个数据包，然后每个任务各取一个训练样本和一个验证样本。两个模型分别更新一次参数，保存并重新加载检查点，再生成验证图表。文件单独写入 runs/smoke_only，不能作为论文复现结果。

### 正式运行

确认 CUDA 检查通过后，从项目根目录运行。默认依次训练热图模型、回归模型，然后统一评估。正式评估使用各自验证误差最小的权重。

~~~powershell
python run_experiments.py --device cuda
python analyze_errors.py
~~~

中途停止后，用相同的参数附加 --resume 续跑。程序按已完成的轮次恢复。做新实验请设新目录，例如 --out runs_seed43 --seed 43，随后分析时指定 --eval-dir runs_seed43/eval_test。训练、评估、单帧预测应使用同一个 --out。若机器没有合适的 GPU，可用 --device cpu，完整训练的耗时需另行评估。

也可以分步运行。下面的前两条命令与一键训练二选一，已有权重时只需运行评估和推理。

~~~powershell
python train.py --model heatmap --device cuda
python train.py --model regression --device cuda
python evaluate.py --model both --split test --device cuda
python inference.py --model heatmap --file open_drawer/episode0.npz --step 0
~~~

单帧预测只用当前帧，输出 prediction.json 和 scene.png。示例输出目录为 runs/heatmap/inference/open_drawer/episode0/0/。想先用检查权重体验推理，可在最后一条命令后追加 --smoke --device cpu。单独评估热图模型可以运行 python evaluate.py --model heatmap --split val，输出到 runs/eval_val/only_heatmap。

## 2　数据从哪里来

数据取自 [LPY/BridgeVLA 公开的 RLBench 关键帧缓存](https://huggingface.co/datasets/LPY/BridgeVLA/tree/293afe8c9a1d8bb13e57b670158d172a091ebc3c/datasets/rlbench/keyframe_cache/size128_v2)。选取每个任务编号 0 至 39 的 NPZ，保留上游字节。manifest.csv 列出每个文件的固定版本 URL、SHA-256、大小、帧数、帧对数和划分。上游数据的使用和再分发以其条款为准。

| 任务 | 目录名 | 轨迹 | 关键帧 | 相邻帧对 |
|---|---|---:|---:|---:|
| 套方柱 | insert_onto_square_peg | 40 | 240 | 200 |
| 形状分拣 | place_shape_in_shape_sorter | 40 | 240 | 200 |
| 打开抽屉 | open_drawer | 40 | 160 | 120 |
| 合计 | | 120 | 640 | 520 |

一条含 N 个关键帧的轨迹提供 N−1 个预测样本。以打开抽屉为例，四帧对应 0→1、1→2、2→3 三次预测。相邻样本共享画面，随机拆帧会让同一场景出现在训练集和测试集。因此先按轨迹分组，再生成帧对。

| 划分 | 每任务轨迹 | 总轨迹 | 关键帧 | 帧对 | 用途 |
|---|---:|---:|---:|---:|---|
| train | 28 | 84 | 448 | 364 | 参数学习 |
| val | 4 | 12 | 64 | 52 | 选择权重、早停 |
| test | 8 | 24 | 128 | 104 | 最终比较 |

具体文件以 data/splits.json 为准。划分由本项目生成，不能与论文官方测试成绩直接比较。三个任务按表格顺序分别使用种子 42、43、44。改变训练种子不改变数据划分。数据包 SHA-256 为 2344734e91579575b5e62946e479f2051d1158dee9e1db585991ff23b5f6abc1。

每个 NPZ 中，rgb 和 pcd 的形状均为 N × 4 × 128 × 128 × 3，分别存储四路 RGB 和与像素对齐的世界坐标点云。gripper_pose 的每行依次是 XYZ、四元数和开合状态。只用第 i 帧观测及状态与任务类别作为推理输入，第 i+1 帧的位置是监督目标。anchor_rgb、anchor_pcd 与 ignore_collisions 保留在文件中，未用作输入。完整字段见 data/README.md。

## 3　实现了哪些步骤

以打开抽屉为例。假设夹爪还在抽屉上方，下一关键帧是靠近把手。单张俯视图只能确定平面位置，把手的高度要从侧面判断。

1. **点云投影**　合并四路点云，保留 X ∈ [−0.3, 0.7]、Y ∈ [−0.5, 0.5]、Z ∈ [0.6, 1.6] 米的点。在俯视 XY、正视 YZ 和侧视 XZ 上分别绘制 128 × 128 图像。同一像素保留靠近虚拟相机的点。输入每张图含 RGB 与相对远近四个通道。
2. **学习二维热图**　用共享的四通道 ResNet-18 提取三张图的特征，融合任务类别嵌入、当前夹爪状态和全局或局部标记。解码器在每张图上输出空间分布。把下一关键帧 XYZ 投影到图上，生成标准差 1.5 像素、截断半径 3σ 的高斯标签。每张图分别做空间 softmax，以交叉熵训练。
3. **恢复三维位置**　将 64³ 个候选点分别投向三张热图，按双线性插值取概率，取平均概率最高的候选点。实现利用正交视图的轴对齐关系，以张量广播计算得分。全局网格间距约为 15.6 毫米。
4. **局部精定位**　以粗预测为中心，从同一帧点云重新渲染边长 0.30 米的小立方体，复用同一网络再解码一次，网格间距约 4.7 毫米。间距是离散化尺度，模型实际误差还取决于预测质量。
5. **区分训练与推理**　训练局部阶段用真值加各轴 ±0.11 米均匀扰动作为裁剪中心。验证和测试只使用全局预测作为中心。真值落在裁剪范围外时仍计入最终误差，另报裁剪覆盖率。

默认设置位于 configs/default.yaml 和两个模型配置文件。热图损失为全局与局部交叉熵之和。回归使用 Smooth L1，β 为 0.02。两者用 AdamW、初始学习率 0.0001、余弦退火、批量 8、最多 40 轮，验证误差连续 8 轮未改善时早停。CUDA 默认使用混合精度。权重随机初始化，热图模型约 1407 万参数，回归模型约 1163 万参数。固定随机种子有助于复查，不保证不同设备结果逐位一致。

## 4　实验怎么比较

| 问题 | 查看方法 | 解读限制 |
|---|---|---|
| 三维定位精度如何 | refined_3v | 观察整体及各任务的位置误差 |
| 解码多用一个视角是否有帮助 | global_1v、global_2v、global_3v | 固定网络、输入和权重，只改变参与三维打分的热图数量 |
| 放大局部能否降低误差 | global_3v 与 refined_3v | 同一模型两阶段的输出，结合裁剪覆盖率解释 |
| 热图定位与直接回归有何差别 | global_3v 与 regression | 编码器结构相同，各自独立训练，预测头、参数量和监督方式不同 |

单视图只使用俯视图打分，缺失的 Z 固定为全局中心高度 1.1 米。双视图加正视图，三视图再加侧视图。三个分支的编码器始终看过全部视图。这个对照只能说明解码环节的差异。回归对照也无法单独归因于热图表示，因为热图模型另外使用局部监督。

### 怎样读结果

正式一键运行完成后，先打开 runs/eval_test/summary.csv。ALL 行按 104 个帧对等权汇总，三个任务分别有 40、40、24 对。若要比较任务难度，优先看分任务行。

| 字段 | 定义 |
|---|---|
| mean_mm、median_mm、max_mm | 预测与示范位置的三维欧氏距离的均值、中位数和最大值，单位毫米 |
| rmse_mm | 先对每个样本的三维距离平方求平均，再开平方 |
| p20_pct、p50_pct | 距离不超过 20 或 50 毫米的样本百分比 |
| crop_coverage_pct | 真值在局部立方体内的比例，仅 refined_3v 填写 |

例如 P@2cm 表示预测点离示范位置不超过 2 厘米的比例。即使位置足够接近，姿态、开合时机和碰撞仍会影响机器人能否完成任务。

- predictions.csv 记录每条预测的文件名、帧号、预测 XYZ、真值 XYZ 和误差。坐标以米存储，误差以毫米存储。
- paired.csv 记录 A 减 B 的平均误差差值。负数代表 A 平均误差较小。每个任务内按整条轨迹配对重采样 2000 次，报告 95% 百分位区间。每任务仅 8 条测试轨迹，区间只反映当前权重下抽样的不确定性。
- errors.png 是误差累积分布图。各模型子目录中有每个任务第一例的三维位置图，热图模型另有示范与预测热图。各张热图按自身峰值归一化，仅比较位置与形状。
- evaluation.json 保存权重轮次、配置、环境、数据指纹和计时。耗时包含设备传输、前向、解码、局部重绘和附加视图分支，排除初始全局投影、指标与绘图。包含首次调用开销，不能据此推断机器人控制频率。
- analyze_errors.py 另存 by_motion.csv 与 refinement_changes.csv。前者按示范位移分组，后者将精定位后误差增加最多的样本排在前面。配合 preview.py --file 和 --step 复查对应样本。
- runs/heatmap 与 runs/regression 各自保留 settings.json、history.csv、history.png、best.pt 和 last.pt。曲线中的两条 loss 都是全局项，训练总损失另见 train_total。热图模型依据精定位后的验证误差选模。每次训练和评估还会写 run_manifest.json，记录环境、数据指纹、命令、配置和输出文件 SHA-256。

## 5　五天安排与复现范围

| 时间 | 主要工作 | 核对内容 |
|---|---|---|
| 第一天 | 解压、环境检查、数据预览和小样本测试 | 120 个文件校验通过，三个任务的目标点投影可见 |
| 第二天 | 训练热图模型 | 看训练曲线与验证位置误差，确认有 best.pt |
| 第三天 | 训练直接回归模型 | 核对划分一致，检查两种模型的验证预测 |
| 第四天 | 固定配置后统一测试 | 汇总五个分支的误差，检查每种方法恰有 104 条记录 |
| 第五天 | 配对比较和失败样本复查 | 判断精定位是否有效，区分粗定位偏差和局部误差 |

这是按单卡 5090D、128 GB 内存设计的工作安排，未实测完成时间。若显存不足可先把 --batch-size 降至 4，再使用新的输出目录重新训练。Windows 默认 --workers 0，排查数据加载问题时先保持该值。

公开缓存没有逐条自然语言指令。项目用任务类别嵌入代替语言条件，可能丢失具体目标的差异。实验没有复现视觉语言大模型预训练、完整动作输出、在线策略执行或真机评估。适合将工作描述为“在 RLBench 三任务子集上实现 BridgeVLA 多视图热图与粗到细三维定位，并设计离线位置预测对照实验”。只有正式运行后才填写误差数字。

## 6　查阅代码

| 本项目文件 | 作用 |
|---|---|
| datasets_lite/records.py、pairs.py | 清单、校验、帧对读取与局部裁剪 |
| geometry/projection.py、heatmap.py、backprojection.py | 投影、监督热图、候选网格打分 |
| models/network.py | 共享视觉编码器、热图解码器与回归头 |
| experiments/training.py、predict.py、evaluation.py | 优化、验证选模、无标签预测与评估 |
| experiments/paired.py、utils/metrics.py | 同一样本上的配对比较和指标统计 |
| utils/plots.py、preview.py | 训练曲线、误差分布、投影与三维场景 |
| utils/artifacts.py、registry.py | 环境、命令、哈希和实验注册 |
| datasets_lite/statistics.py、baseline.py | 数据卡片和非学习基线 |
| tests/ | 可独立运行的单元测试 |

原方法可对照 [BridgeVLA 官方仓库](https://github.com/BridgeVLA/BridgeVLA/tree/bridgevla) 的 [空间 softmax 与三维位置恢复](https://github.com/BridgeVLA/BridgeVLA/blob/d5199839650f834eac9b3a92ec27f7866f59e57d/finetune/bridgevla/mvt/mvt_single.py#L445-L471)、[渲染器中的三维候选点打分](https://github.com/BridgeVLA/BridgeVLA/blob/d5199839650f834eac9b3a92ec27f7866f59e57d/finetune/bridgevla/libs/point-renderer/point_renderer/rvt_renderer.py#L172-L263) 与 [RLBench 工作空间边界](https://github.com/BridgeVLA/BridgeVLA/blob/d5199839650f834eac9b3a92ec27f7866f59e57d/finetune/RLBench/utils/peract_utils_rlbench.py#L8-L18)。本项目采用独立的轻量编码器、投影实现和评估协议。


