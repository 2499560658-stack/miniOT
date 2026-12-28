# miniOT 小鼠脑空间重建与潜在通信

基于 Spl-ISO-Seq2 Sample 1 的可复现实验。Step 1 在同一张切片内构建伪 spot，做转录本图正则化去卷积和最优传输。Step 2 先用增强版预测比例筛选相邻格点，再用原始切片的细胞坐标与单细胞表达核查具体细胞对。

[实验报告](docs/小鼠脑miniOT实验报告.docx) · [数学建模与算法](docs/小鼠脑miniOT数学建模与算法.docx) · [Step 2 组会汇报](docs/小鼠脑Step2组会汇报.pptx) · [方法示意图](docs/workflow.png) · [原始数据](https://github.com/2499560658-stack/miniOT/releases/tag/sample1-v1)

## 快速复现（CPU）

使用 Python 3.12，建议至少 16 GB 内存、10 GB 可用磁盘。在项目根目录运行。每个阶段使用独立输出目录。新实验建议使用新克隆目录，保留此前生成的 work。

```bash
git clone https://github.com/2499560658-stack/miniOT.git
cd miniOT
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell 用 .venv\Scripts\Activate.ps1 激活
python -m pip install -r requirements.txt
python reproduce.py quick
```

quick 自动下载原始数据、核验 SHA-256、生成输入矩阵，读取 reference/isoform_4485236_proportions.tsv 中已保存的校准结果，再从头计算 Step 2。脚本按记录排序后核对四张结果表。它跳过 Step 1 的 GPU 训练。可单独执行 python reproduce.py data 下载和校验数据，或执行 python reproduce.py check 复核 Step 2。

## 从原始数据训练并复现 Step 1 和 Step 2

建议 Linux、CUDA GPU（原实验使用 A100）、至少 32 GB 主机内存、40 GB 可用磁盘。使用独立的新目录，避免与 quick 的输出重名。依赖文件固定了本项目的直接依赖版本。CUDA 驱动、硬件和浮点运算顺序可能导致微小差异。原训练环境的完整包清单未保存，GPU 复跑需要对照下方指标。

```bash
python -m pip install -r requirements-gpu.txt
python reproduce.py full
```

full 顺序执行以下阶段，也可分开运行。

1. **prepare** 从原始文件提取 singlet 和有效长读长 UMI。网格原点为 (5722, 4490)，边长 200 个原始单位，即 100 μm。保留至少 50 个有效基因 UMI 的格点。使用 grid_200，另生成 grid_400 作为覆盖检查。
2. **tune** 先按增强版调参块的逐格点平均 RMSE 比较 γ = 100、200、400 与第 3、10、25、50、75、100 次更新，再比较图强度 0.01、0.025、0.05 和近邻数 4、8、12。每次扫描均验证是否得到已记录的配置。
3. **train** 使用 γ = 400、更新 3 次、转录本图强度 0.05、8 近邻、5 UMI 收缩，关闭共同覆盖加权。AdamW 学习率 0.003、权重衰减 0.01、种子 0、float64。对数域 Sinkhorn 的容差为 10⁻⁶，迭代上限为 50,000。校准以增强版调参 RMSE 选择 θ = 0.25，两版共用。可在 prepare 后直接运行 train，跳过参数扫描，使用上述固定参数。
4. **step2** 读取 work/calibrated/isoform/proportions.tsv，独立重建格点和细胞对筛选。仅使用增强版。脚本核对报告中的结果，若不同会保留输出以供检查。

原始坐标仅用于构建格点、留出评分与单细胞核查。训练使用全片表达与参考类型。空间分块按格点中心坐标除以 800 后向下取整，使用固定字符串 mouse-s1-v1 和块坐标的 SHA-256 值对 5 取模。余数 0 为留出。该设计评估同一切片的重建能力。

### 对照方法与报告图

完成 full 后，使用独立环境安装 requirements-baselines.txt。novoSpaRc 原实验申请 128 GB 主机内存，运行约 15 小时。DestVI 需要 GPU。每个方法可单独运行，最终两张图由 figures 生成。这里给出对照环境的候选版本，未在本机复跑。

```bash
python -m pip install -r requirements-baselines.txt
python reproduce.py random
python reproduce.py novosparc
python reproduce.py tangram
python reproduce.py destvi
python reproduce.py figures
```

Random Sinkhorn 取种子 0、1、2 均值。novoSpaRc 使用 5 近邻、alpha_linear 0.5、epsilon 0.0005 和 POT 对数域 Sinkhorn。Tangram 使用 clusters 模式、1,000 轮。DestVI 的参考和空间模型各训练 50 轮。原始报告图见 figures/。

## 校验结果

| 项目 | 参考值 |
| --- | --- |
| X、Y_gene、Y_isoform | 32,289 × 16,978；2,494 × 16,978；2,494 × 31,942 |
| 调参和留出 | 24,326 / 7,963 个细胞，1,940 / 554 个格点 |
| miniOT-gene+iso | q90 77.28%，IQR 84.54%，平均 RMSE 0.078663 |
| miniOT-gene | q90 76.13%，IQR 84.00%，平均 RMSE 0.078397 |
| Step 2 格点图 | 2,494 个格点，4,577 条无向边 |
| Step 2 候选 | 211 对可匹配分子，51 种候选组合 |
| 24 μm 核查 | 16 种组合、8 对配体–受体、160 对有向细胞 |

q90 表示真实格点落入该细胞权重高于第 90 百分位的候选集合，约 250 个候选格点。Step 2 使用共享边的四邻接，预测比例和参考类型检出率均需达到 5%，每个方向要求至少 5 个不同发送格点和 5 个不同接收格点。原始细胞坐标用于核查距离，24 μm 为局部邻域尺度。结果是基于表达和空间邻近的潜在通信候选，尚未进行显著性检验。

## 数据来源与许可

三份原始文件均从 Michielsen、Przhibelskiy、Foord、Tomescu、Hajirasouliha 和 Tilgner 的 [Zenodo 数据集](https://doi.org/10.5281/zenodo.19499423) 中提取，遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。文件内容未修改。发布时分卷，按 data/parts.json 顺序拼接并用 data/SHA256SUMS 验证。原始文件也可通过 python src/zenodo.py 从 Zenodo 归档提取，随后运行 python reproduce.py data 核验。这条路径需额外预留归档空间。

- Sample1_cellbin_adjusted.h5ad 提供参考表达、细胞标签和坐标。
- S1_PB.UMI_filtered.ED4.allinfo.gz 提供长读长分子记录。
- Sample1_barcodeToPos.CellID.tsv.gz 是补充条形码定位表。当前计算直接使用 h5ad 坐标。
- data/CellChatDB.mouse.rda 来自 [CellChat](https://github.com/jinworks/CellChat/blob/main/data/CellChatDB.mouse.rda)。data/mouse_secreted.csv 是其分泌型单基因配体与受体去重列表。参见 [Jin 等，2021](https://doi.org/10.1038/s41467-021-21246-9)。
- src/ddn.py 来自 [scDOT](https://github.com/namtk/scDOT)，原版权和 MIT 许可见 docs/scDOT-LICENSE.txt。保留其近似反向传播，用 scdot_author_log_ot.py 在对数域实现前向求解。

## 文件与验证范围

reference/ 保存锁定参数、增强版比例和四张核查表。work/ 由本地计算建立。原始矩阵和 Step 2 已在 Python 3.12.7 下复算，三份矩阵逐元素一致，四张表按记录排序一致。GPU 完整训练及其他对照在原超算完成，本次发布环境未重新运行这些训练。完整训练与对照图脚本的执行结果应以实际运行日志为准。
