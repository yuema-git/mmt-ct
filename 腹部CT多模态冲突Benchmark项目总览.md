# 腹部 CT 多模态冲突 Benchmark 项目总览

更新时间：2026-07-19  
当前正式代码：`/data/my/mmc/mmc_ct`  
当前发布包：`/data/my/mmc_ct_image_integrity_final_20260717_v4.tar`

## 1. 项目目标

本项目用于构建腹部 CT 图像—文本多模态冲突 Benchmark。它不是单纯的肿瘤贴图工具，也不是自由文本生成器，而是由两条受控流水线组成：

1. 图像侧使用 DiffTumor 在真实腹部 CT 中生成病灶候选，通过自动质量控制选出最可信结果。
2. 文本侧从最终 CT、器官 mask 和实际可见病灶 mask 重新提取结构化事实，默认由 Qwen 生成自然英文报告，再经过确定性规则门控。
3. Benchmark 只允许对结构化 claim 做受控修改，并在写出前重新审计图像、claim、报告和修改元数据。

项目遵循以下原则：

```text
图像决定事实
结构化claim决定允许表达的内容
Qwen只改善语言，不创造事实
任何缓存的passed/score/validation都不能替代重新计算
计划mask不能直接作为实际gold
```

## 2. 总体架构

```mermaid
flowchart TD
    A["Original abdominal CT"] --> B["Organ mask and seed plan"]
    B --> C["96³ ROI and planned lesion masks"]
    C --> D["DiffTumor generates 4–8 candidates"]
    D --> E["Recomputed image QC and ranking"]
    E --> F["Selected edited CT and visible lesion masks"]
    F --> G["Image-grounded fact extraction"]
    G --> H["Structured claims"]
    H --> I["Qwen English report rewrite"]
    I --> J["Claim-scoped deterministic text gate"]
    H --> K["Single-field claim mutation"]
    K --> L["TextConflict / Near Hard Negative"]
    J --> M["Clean benchmark sample"]
    L --> N["Conflict benchmark sample"]
    M --> O["Final benchmark audit"]
    N --> O
```

## 3. 代码目录

```text
mmc_ct/
├── image_side/
│   ├── adapters/difftumor.py   DiffTumor官方代码和权重adapter
│   ├── geometry.py             ROI、condition mask、连通组件和alpha
│   ├── pipeline.py             4–8候选生成、融合和最佳候选选择
│   ├── qc.py                   HU、纹理、覆盖率、连续性和综合评分
│   ├── validation.py           从数组重新计算结果不变量
│   ├── nifti_io.py             NIfTI几何校验和原子化保存
│   ├── benchmark.py            可信图像Benchmark出口
│   └── schema.py               请求、候选、QC和结果结构
├── text_side/
│   ├── facts.py                CT和mask派生病灶事实
│   ├── claims.py               LesionFact到StructuredClaim
│   ├── reports.py              英文baseline、Qwen门控和报告校验
│   ├── conflicts.py            单字段claim修改
│   ├── benchmark.py            Clean/TextConflict/Near构建与审计
│   ├── qwen.py                 本地Qwen延迟加载adapter
│   ├── nifti_io.py             文本侧NIfTI和JSON读写
│   └── schema.py               事实、claim、报告和修改结构
├── scripts/
│   ├── generate_difftumor_candidates.py
│   ├── analyze_text_case.py
│   ├── build_text_benchmark.py
│   ├── suggest_image_seed.py
│   ├── validate_difftumor_assets.py
│   ├── validate_couinaud_outputs.py
│   └── setup_server_conda_envs.sh
├── schemas/
│   └── image_conflict_row.schema.json
├── tests/
│   ├── test_image_side.py
│   ├── test_text_side.py
│   └── test_abdomen_data.py
├── 图像侧项目详细解析.md
├── 文本侧项目详细解析.md
└── MODEL_SETUP.md
```

### 3.1 本地代码结构

Windows本地工作区：

```text
C:\Users\马越\Desktop\5aagent\mmc_ct
```

本地目录用于：

- 阅读和修改源代码；
- 使用mock learned adapter运行不需要GPU的图像逻辑测试；
- 运行文本事实、claim、冲突和报告门控测试；
- 打包不含`__pycache__`与`.pyc`的服务器发布tar；
- 保存项目设计和详细解析文档。

当前本地开发环境：

| 项目 | 当前值 |
|---|---:|
| 操作系统 | Windows，本地Codex工作区 |
| Python | 3.13.13 |
| NumPy | 2.5.1 |
| SciPy | 1.18.0 |
| NiBabel | 5.4.2 |
| pytest | 9.1.1 |
| 本地包目录大小 | 约885 KB，包含测试运行产生的缓存 |

本地不承担正式DiffTumor GPU推理，也不把测试adapter结果标记为production。正式结果必须在服务器使用真实代码、权重和GPU生成。

### 3.2 本地与服务器映射

| 内容 | 本地 | 服务器 |
|---|---|---|
| 正式Python包 | `C:\Users\马越\Desktop\5aagent\mmc_ct` | `/data/my/mmc/mmc_ct` |
| 发布包 | Windows临时目录中的v4 tar | `/data/my/mmc_ct_image_integrity_final_20260717_v4.tar` |
| 模型代码 | 本地下载目录曾用于上传 | `/data/my/models/abdomen_ct/DiffTumor` |
| 模型权重 | 本地下载后上传 | `/data/my/models/abdomen_ct/DiffTumor_weights` |
| CT数据 | 不纳入代码包 | `/data/my/CT/abdomen_core` |
| 正式输出 | 可按需scp下载 | `/data/my/mmc/outputs/mmc_ct` |

部署不是在服务器旧目录上逐文件覆盖。正确流程是：

```text
local source
  ↓ exclude pycache/pyc
release tar
  ↓ scp
new server staging
  ↓ full tests
replace /data/my/mmc/mmc_ct
  ↓ official-path tests + real model smoke
remove staging and old release
```

### 3.3 核心代码文件与主要interface

| 文件 | 主要interface | 代码职责 |
|---|---|---|
| `image_side/pipeline.py` | `generate_best_image()` | 校验请求、确认模型身份、生成候选、融合、排序、构造mask、调用最终审计 |
| `image_side/qc.py` | `evaluate_candidate()` | 从实际数组计算HU、覆盖率、纹理、连续性和可信评分 |
| `image_side/validation.py` | `audit_image_generation_result()` | 不信任旧QC，重建condition/alpha并重新计算所有结果不变量 |
| `image_side/nifti_io.py` | `load_request()`、`save_result()` | NIfTI空间校验、安全加载、保存前重审计和原子替换 |
| `image_side/adapters/difftumor.py` | `DiffTumorModel.generate()` | 官方VQGAN/扩散模型加载、轴变换、随机状态隔离和GPU推理 |
| `image_side/benchmark.py` | `build_image_benchmark_rows()` | 完整重提取B facts用于审计，只构造B+A图像Conflict样本 |
| `text_side/pipeline.py` | `analyze_text_case()`、`generate_text_case()` | 事实→claim→baseline→Qwen→规则门控 |
| `text_side/facts.py` | `extract_lesion_facts()` | 连通组件、尺寸、HU、纹理、位置和实际改变证据 |
| `text_side/claims.py` | `claims_from_facts()` | 将可报告事实投影为稳定的StructuredClaim |
| `text_side/reports.py` | `validate_report()` | claim级逐句事实绑定、禁词、否定范围和安全回退 |
| `text_side/conflicts.py` | `mutations_for_claim()` | 生成和验证允许的单字段claim修改 |
| `text_side/benchmark.py` | `build_text_benchmark()`、审计函数 | 构建三类文本子集并重新验证source、mutation和candidate |

## 4. 服务器模型和环境

### 4.0 服务器实际信息

以下信息来自2026-07-17对`my-server`的只读检查，不包含SSH密钥、密码、访问token或公网地址。

| 项目 | 当前值 |
|---|---|
| SSH别名 | `my-server` |
| 主机名 | `instance-5z0uedku` |
| 操作系统 | Ubuntu 24.04.1 LTS Noble |
| Kernel | Linux 6.8.0-71-generic x86_64 |
| CPU | Intel Xeon Platinum 8350C @ 2.60GHz |
| CPU拓扑 | 1 socket，14 cores，28 threads |
| 内存 | 235 GiB |
| Swap | 0 |
| GPU 0 | NVIDIA A100-SXM4-80GB，81920 MiB |
| GPU 1 | NVIDIA A100-SXM4-80GB，81920 MiB |
| NVIDIA Driver | 580.159.03 |
| `/data` | 984 GB，总使用941 GB，可用43 GB，使用率96% |
| `/` | 40 GB，总使用19 GB，可用19 GB，使用率50% |

运维注意：`/data`使用率已经达到96%。批量生成前必须预估候选NIfTI、CT副本和历史输出占用，避免磁盘写满导致原子保存失败。当前项目代码本身很小，空间主要被CT数据、模型权重和历史生成结果占用。

服务器顶层项目布局：

```text
/data/my/
├── mmc/
│   ├── mmc_ct/                         当前唯一正式代码
│   └── outputs/mmc_ct/                 生成、事实和benchmark输出
├── mmc_ct_image_integrity_final_20260717_v4.tar
├── CT/abdomen_core/                    腹部CT核心数据
├── models/
│   ├── abdomen_ct/
│   │   ├── DiffTumor/
│   │   ├── DiffTumor_weights/
│   │   └── TotalSegmentator_home/
│   └── qwen/
└── conda-envs/
    ├── mmc-core/
    ├── difftumor/
    ├── qwen/
    └── totalseg/
```

服务器正式代码目录与本地包保持同一模块结构；`__pycache__`不属于发布内容：

```text
/data/my/mmc/mmc_ct/
├── __init__.py
├── CONTEXT.md
├── MODEL_SETUP.md
├── datasets.py
├── io.py
├── masks.py
├── schema.py
├── requirements-difftumor.txt
├── image_side/
│   ├── adapters/
│   │   └── difftumor.py
│   ├── benchmark.py
│   ├── geometry.py
│   ├── model.py
│   ├── nifti_io.py
│   ├── pipeline.py
│   ├── qc.py
│   ├── schema.py
│   └── validation.py
├── text_side/
│   ├── benchmark.py
│   ├── claims.py
│   ├── conflicts.py
│   ├── facts.py
│   ├── mask_claims.py
│   ├── nifti_io.py
│   ├── pipeline.py
│   ├── qwen.py
│   ├── reports.py
│   └── schema.py
├── scripts/
│   ├── analyze_text_case.py
│   ├── build_abdomen_source_cases.py
│   ├── build_text_benchmark.py
│   ├── generate_difftumor_candidates.py
│   ├── suggest_image_seed.py
│   ├── validate_couinaud_outputs.py
│   └── validate_difftumor_assets.py
├── tests/
│   ├── test_abdomen_data.py
│   ├── test_image_side.py
│   └── test_text_side.py
├── 图像侧项目详细解析.md
├── 文本侧项目详细解析.md
├── 腹部CT多模态冲突Benchmark纪要.md
└── 腹部CT多模态冲突Benchmark项目总览.md
```

正式导入根目录是`/data/my/mmc`，因此Python模块名始终是`mmc_ct`。模型仓库、权重、原始CT和输出目录都在代码包之外，防止模型文件或生成数据被误当成源码发布。

当前主要目录容量：

| 路径 | 容量 |
|---|---:|
| `/data/my/mmc/mmc_ct` | 约404 KB，不含缓存 |
| `/data/my/mmc/outputs/mmc_ct` | 约2.1 GB |
| `/data/my/CT/abdomen_core` | 约88 GB |
| `/data/my/models/abdomen_ct/DiffTumor` | 约192 MB |
| `/data/my/models/abdomen_ct/DiffTumor_weights` | 约1.9 GB |
| Couinaud Dataset570 | 约237 MB |
| Qwen3-8B模型目录 | 约16 GB |

当前核心数据目录：

```text
/data/my/CT/abdomen_core/
├── MSD/
│   ├── Task03_Liver/
│   │   ├── imagesTr/
│   │   ├── imagesTs/
│   │   └── labelsTr/
│   └── Task07_Pancreas/
│       ├── imagesTr/
│       ├── imagesTs/
│       └── labelsTr/
└── KiTS23/kits23/
    └── dataset/
```

`/data/my/mmc/outputs/mmc_ct`中仍有早期pilot、exophytic实验和文本smoke的历史结果目录。这些是数据产物，不是Python代码，不会被`PYTHONPATH=/data/my/mmc`导入。当前正式图像侧验证结果为：

```text
/data/my/mmc/outputs/mmc_ct/image_side/liver_10_integrity_v4
```

### 4.1 DiffTumor

```text
/data/my/models/abdomen_ct/DiffTumor
/data/my/models/abdomen_ct/DiffTumor_weights/
├── AutoencoderModel/AutoencoderModel.ckpt
└── DiffusionModel/
    ├── liver_early.pt
    ├── liver_noearly.pt
    ├── kidney_early.pt
    ├── kidney_noearly.pt
    ├── pancreas_early.pt
    └── pancreas_noearly.pt
```

图像侧正式接口只接受运行时类型为 `DiffTumorModel` 的adapter。测试模型必须显式开启 `allow_test_model=True`，且结果会被标记为 `production_eligible=False`，不能进入正式Benchmark。

### 4.2 Qwen

默认文本模型：

```text
/data/my/models/qwen/models/Qwen--Qwen3-8B/snapshots/master
```

可通过环境变量覆盖：

```bash
export MMC_QWEN_TEXT_MODEL=/path/to/qwen/checkpoint
```

### 4.3 Couinaud分段

```text
/data/my/models/abdomen_ct/TotalSegmentator_home/nnunet/results/Dataset570_ct_liver_segments
```

只有分段输出通过覆盖率、泄漏和连通组件门控后，S1–S8才可以进入自动报告。

### 4.4 Conda环境

```text
/data/my/conda-envs/mmc-core    通用代码和测试
/data/my/conda-envs/difftumor  DiffTumor推理
/data/my/conda-envs/qwen       Qwen报告生成
/data/my/conda-envs/totalseg   TotalSegmentator
```

环境版本实测：

| 环境 | Python | 关键包 |
|---|---|---|
| `mmc-core` | 3.11.15 | NumPy 2.4.6、SciPy 1.17.1、NiBabel 5.4.2、pytest 9.1.1 |
| `difftumor` | 3.9.23 | Torch 1.11.0、PyTorch Lightning 1.6.4 |
| `qwen` | 3.11.15 | Torch 2.5.1+cu124、Transformers 4.57.1、Accelerate 1.14.0、SciPy 1.17.1、NiBabel 5.4.2 |
| `totalseg` | 3.11.15 | TotalSegmentator 2.15.0、nnUNet v2 2.8.1、Torch 2.13.0 |

DiffTumor环境保持旧版依赖，是因为官方实现依赖对应的Lightning/Hydra/VQGAN调用方式。不要为了“统一版本”直接把它升级到Qwen或mmc-core的Torch版本。

## 5. 图像侧完整生成逻辑

### 5.1 输入

`ImageGenerationRequest`需要：

```text
case_id
organ: liver | kidney | pancreas
original_ct: 原始HU三维数组
organ_mask: 精确boolean器官mask
spacing_mm
seed_voxel
target_diameter_mm
phase
stage: early | noearly，可选
```

入口会拒绝：

- 非三维或shape不对齐；
- 非HU、NaN或Inf CT；
- 非boolean、空、含异常标签的器官mask；
- seed越界或不在器官内；
- 不安全case_id；
- 非有限spacing、直径、stage或配置；
- 多标签mask未明确指定 `organ_label`；
- header spacing与affine不一致、shear或奇异NIfTI。
- seed计划区域存在训练窗外、空气/脂肪、高密度结构或异常HU离散度污染。

### 5.2 Seed组件和ROI

器官mask先选取包含seed的连通组件。双肾同时存在时，左肾seed不会让alpha扩散到右肾。

随后以seed为中心构建固定：

```text
96 × 96 × 96 voxel ROI
```

靠近体积边界时，CT用-175 HU填充，mask用0填充，并保存完整写回位置。

### 5.3 计划病灶

每个候选根据独立稳定seed生成轻度不规则的三维椭球condition mask。计划mask只控制位置和直径，不提供病灶灰度或手工纹理。

```text
planned lesion geometry → DiffTumor condition
```

候选seed为：

```text
SHA256(global_seed : case_id : candidate_index)
```

### 5.4 DiffTumor推理

```text
clip(HU, -175, 250)
        ↓
normalize to [0,1]
        ↓
mask planned lesion region
        ↓
VQGAN encode
        ↓
organ/stage-specific diffusion sampling
        ↓
VQGAN decode
        ↓
normalized output [0,1]
```

模型输出shape错误、NaN、Inf或越过[0,1]时，该候选记为 `invalid_model_output`，保存原ROI占位，不保存荒谬HU数组。

### 5.5 融合

```text
edited = original × (1-alpha) + generated × alpha
```

alpha仅存在于seed器官组件内，且满足：

```text
edited_ct[~edit_support_mask] == original_ct[~edit_support_mask]
```

## 6. 图像mask定义

```text
planned_lesion_mask  模型condition计划区域，不直接作为gold
full_lesion_mask     planned ∩ actual_change，实际可见病灶gold
lesion_core_mask     full lesion内部距离边界大于1.5 mm的区域
intra_organ_mask     full lesion ∩ organ
extra_organ_mask     full lesion − organ
blend_mask           edit support内、full lesion外的过渡区域
actual_change_mask   |edited-original| ≥ 2 HU
edit_support_mask    alpha > 0，唯一允许改变的区域
displacement_mask    当前器官内模式恒为0
```

候选至少需要90%的 `planned_lesion_mask` 成为可见改变，否则以 `insufficient_visible_lesion_coverage` 淘汰。

## 7. 图像自动QC

### 7.1 硬门槛

候选出现以下任一情况即淘汰：

- shape、NaN、Inf或归一化范围错误；
- HU超出允许范围；
- condition不在seed器官组件；
- 直径不在目标的0.70–1.20倍；
- 编辑支持泄漏到器官外或另一器官组件；
- 可见覆盖率低于90%；
- 局部HU参考不足；
- 病灶与器官对比小于5 HU或大于180 HU；
- 内部纹理标准差低于2 HU；
- 低频纹理标准差低于1 HU；
- 高频相邻体素差异过强；
- 内部纹理标准差大于90 HU；
- 中央有效切片连续性异常。
- 生成前condition区域训练窗外、低HU或高HU污染比例超过5%；
- 生成前condition区域稳健HU范围或标准差异常。

因此以下两种错误都会被拒绝：

```text
均匀低密度灰度块
逐体素棋盘式伪纹理
```

### 7.2 综合排序

通过硬门槛后，按以下可信度组合排序：

```text
0.27 × contrast plausibility
+ 0.30 × low-frequency texture and coherence
+ 0.20 × visible change coverage
+ 0.10 × organ containment
+ 0.13 × blend boundary smoothness
```

分数偏好合理区间，不再简单奖励对比度或标准差越大越好。

### 7.3 重新审计

审计不会信任候选保存的 `passed`、`score` 或 `rank`，而是重新：

1. 计算candidate seed；
2. 重建condition mask；
3. 重建alpha；
4. 重新计算QC；
5. 重新排序；
6. 核对selected candidate；
7. 核对完整CT融合公式；
8. 核对所有mask语义。

该审计在生成返回、保存和Benchmark出口分别执行。

## 8. 图像保存

`save_result()`先写入同级临时目录，全部文件成功后原子替换目标目录。重复生成时不会混入上一轮候选。

```text
output_dir/
├── edited_ct.nii.gz
├── planned_lesion_mask.nii.gz
├── full_lesion_mask.nii.gz
├── lesion_core_mask.nii.gz
├── intra_organ_mask.nii.gz
├── extra_organ_mask.nii.gz
├── blend_mask.nii.gz
├── actual_change_mask.nii.gz
├── edit_support_mask.nii.gz
├── displacement_mask.nii.gz
├── generation_manifest.json
└── candidates/<candidate_id>/
    ├── generated_roi_hu.nii.gz
    ├── condition_mask_roi.nii.gz
    └── alpha_roi.nii.gz
```

## 9. 文本侧事实提取

文本侧不从自然语言猜事实，而是从最终图像重新计算：

```text
edited CT
original CT
full visible lesion mask
organ mask
spacing and affine
optional Couinaud masks
```

每个病灶生成 `LesionFact`，主要包括：

```text
organ
presence
size and volume
count
laterality and location
density
texture
exophytic status
actual change evidence
```

### 9.1 位置

- 肾脏：左/右 + 上极/中部/下极；
- 肝脏：肝脏粗位置；Couinaud输出通过门控后可报告S1–S8；
- 胰腺：当前只自动报告pancreas，不猜测头/颈/体/尾。

双肾病灶按各自连通组件和真实RAS几何独立确定侧别。病例级laterality不能覆盖双侧几何。

### 9.2 HU密度

病灶中位HU与同器官局部参考环比较，结合期相和参考离散程度，生成：

```text
hypodense
isodense
hyperdense
indeterminate / not reportable
```

### 9.3 纹理

结合robust HU range、局部参考、entropy、neighbor contrast和病灶体积，生成：

```text
homogeneous
heterogeneous
indeterminate / not reportable
```

## 10. 事实可报告等级

```text
A  数据集标签或受控生成记录直接提供
B  可重复几何或算术确定
C  模型或校准图像测量，需要QC后报告
D  现有证据不支持，禁止自动报告
```

典型映射：

```text
presence         A
organ            A
size             B
count            B
laterality       B
coarse location  A/B
Couinaud segment C
density          C
texture          C
pathology        D
malignancy       D
metastasis       D
```

## 11. Claim和英文报告

### 11.1 StructuredClaim

自然语言报告之前先生成结构化claim：

```text
claim_id
lesion_id
organ
presence
finding
laterality
location
size_mm
count
density
texture
exophytic
evidence_levels
```

### 11.2 默认Qwen

生产接口 `generate_text_case()` 默认调用Qwen。Qwen输入为已经确定的结构化claim和确定性英文baseline。

Qwen只能改变表达方式，不能新增：

- 良恶性；
- metastasis；
- invasion；
- pathology；
- 未测量的强化模式；
- 未提供的器官、位置或病灶。

### 11.3 Claim级报告门控

校验不使用全文关键词词袋。每个claim必须在 `Findings` 的同一句中同时绑定：

```text
organ
polarity
laterality/location
size
count
density
texture
exophytic status
```

因此即使全文包含所有正确词汇，只要把左肾病灶的大小、密度或纹理写到右肾病灶上，也会被拒绝。

Qwen失败、遗漏事实、增加事实或语言门控不通过时，自动退回确定性英文baseline，并记录：

```text
report_source = deterministic_baseline
report_warning
```

## 12. 文本冲突类型

当前只保留：

```text
CleanSet
TextConflictSet
NearHardNegativeSet
```

正式冲突字段包括：

```text
existence_mismatch
organ_mismatch
laterality_mismatch
location_mismatch
size_mismatch
count_mismatch
type_mismatch
density_mismatch
texture_mismatch
```

每次TextConflict只允许修改一个语义字段。修改数量时保留最大径、位置、密度和纹理；单侧肾脏存在性修改不能生成“双肾无异常”。

`NearHardNegativeSet`要求：

- 同一器官；
- 单病灶；
- 只有一个临床有意义的差异字段；
- 大小、侧别、位置、密度、纹理和外生性重新计算差异。

以下类型已删除：

```text
FarCaseMismatchSet
cross_case_mismatch
```

## 13. Benchmark最终门控

### 13.1 文本Benchmark

写出前重新检查：

- 持久化JSON中的validation不能被直接信任；
- LesionFact和StructuredClaim数量、值和病灶ID一致；
- mutation original/mutated真实只有允许字段变化；
- 未命中的claim逐字段不变；
- candidate report与candidate claims逐句一致；
- Near样本只有一个差异；
- case split不泄漏。

### 13.2 图像Benchmark

图像Benchmark出口要求：

- 正式DiffTumor结果；
- selected且重新审计通过；
- 原始NIfTI A与编辑NIfTI B真实存在并保存SHA-256；
- 用“原病例lesion mask ∪ 生成lesion mask”从B重新提取完整claims/report；
- B的claims/report仅作审计留底，不输出B+B clean row；
- 正式row只是图像B+原始report/claims A，且确实冲突；
- 运行时适配层仅根据固定渲染规格读取NIfTI，不读取gold来选片。

## 14. 核心代码调用链与检验逻辑

### 14.1 `generate_best_image()`代码逻辑

该函数是图像侧正式interface。简化后的实现逻辑如下：

```python
def generate_best_image(request, model, config):
    validate_request(request)
    assert config_is_valid(config)
    assert isinstance(model, DiffTumorModel) or config.allow_test_model

    original_roi, placement = extract_roi(original_ct, seed, (96, 96, 96))
    organ_roi = extract_roi(organ_mask, seed, (96, 96, 96))
    organ_roi = component_containing_seed(organ_roi, seed_in_roi)
    normalized_ct = clip_and_normalize(original_roi, -175, 250)

    candidates = []
    for index in range(candidate_count):
        candidate_seed = sha256_seed(global_seed, case_id, index)
        condition = build_seed_connected_ellipsoid(candidate_seed)
        alpha = gaussian_boundary(condition) * seed_organ_component

        try:
            model_output = model.generate(...)
            reject_reserved_provenance_overrides(model_output)
            if invalid_shape_or_range_or_finite(model_output):
                candidate = invalid_placeholder(original_roi)
            else:
                generated_hu = denormalize(model_output)
                composed_roi = compose(original_roi, generated_hu, alpha)
                qc = evaluate_candidate(...)
                candidate = ImageCandidate(generated_hu, condition, alpha, qc)
        except Exception:
            candidate = model_error_placeholder(original_roi)

        candidates.append(candidate)

    candidates = sort(passed_first, score_descending, candidate_id)
    if no_candidate_passed:
        result = failed_result_with_original_ct()
    else:
        result = write_selected_candidate_back_to_full_volume()
        result.planned_lesion_mask = selected_condition
        result.actual_change_mask = abs(edited - original) >= threshold
        result.full_lesion_mask = planned & actual_change

    audit_image_generation_result(request, result, config)
    return result
```

重要设计点：

- 模型调用之外的程序只负责geometry、融合和检验，不生成病灶纹理；
- 每个候选有独立异常隔离；
- 失败候选存原ROI占位，避免错误数组进入审计文件；
- 全部失败时完整CT逐体素保持原值；
- 返回前一定重新审计，不存在“调用方记得审计才安全”的前置条件。

### 14.2 `evaluate_candidate()`指标逻辑

主要指标均从数组重新计算：

```text
containment
  = voxels(condition ∩ seed_organ_component) / voxels(condition)

visible_change_fraction
  = mean(|composed-original| >= 2 HU inside condition)

delta_hu
  = median(composed lesion core) - median(local organ reference ring)

texture_std
  = std(composed values in lesion interior)

low_frequency_texture_std
  = std(GaussianSmooth(composed) in lesion interior)

neighbor_contrast
  = mean absolute difference of valid adjacent lesion voxels
```

局部参考区不是全器官平均，而是病灶外2–10 mm的器官内ring，并裁掉2%和98%极端值。这样可以减少远端血管、不同叶段或增强不均匀对病灶对比的影响。

高频门控使用：

```text
neighbor_contrast > max(12 HU, 1.25 × texture_std)
```

它用于拒绝棋盘噪声或逐体素伪纹理。低频标准差则确保不是纯色灰度块。

评分不是gold标签，而是通过硬门槛后的候选排序依据。任何硬失败都会让`passed=False`，不能靠较高总分被选中。

### 14.3 `audit_image_generation_result()`重算逻辑

审计首先核对结果shape、finite、case_id、status和候选数，然后对每个candidate执行：

```python
expected_seed = stable_candidate_seed(config.seed, request.case_id, index)
expected_condition = condition_mask(seed_component, expected_seed, target_size)
expected_alpha = alpha_from_mask(expected_condition) * seed_component
expected_composed = original * (1-alpha) + generated * alpha
expected_qc = evaluate_candidate(expected_composed, ...)
```

随后强制比较：

```text
stored seed      == expected seed
stored condition == expected condition
stored alpha     ~= expected alpha
stored QC        == recomputed QC
stored ordering  == recomputed ordering
selected rank    == 1 and passed
result CT        ~= recomputed composition
planned mask     == selected condition writeback
full mask        == planned ∩ actual_change
actual change    ⊆ edit support
support          ⊆ seed organ component
```

因此修改manifest中的`passed=true`、交换rank、恢复原图但保留旧QC、或在support外修改一个体素都会失败。

### 14.4 `save_result()`原子保存逻辑

```text
audit current in-memory result
        ↓
validate reference NIfTI shape/affine/spacing
        ↓
write everything to .<output>.tmp-<random>
        ↓
if old output exists: rename to temporary backup
        ↓
atomic replace temp → output
        ↓
delete temporary backup
```

写入任何阶段失败时，临时目录被删除；若旧目录已经改名但新目录没有就位，则恢复旧目录。candidate_id必须匹配安全字符规则，不能包含路径穿越。

### 14.5 `extract_lesion_facts()`代码逻辑

```python
def extract_lesion_facts(case):
    validate_aligned_arrays_and_hu(case)
    crop_all_arrays_once_to_shared_roi()
    components = connected_components(lesion_mask)

    for component in components:
        if voxels < 8:
            warn_and_ignore()
        if overlap(component, organ_mask) < 0.10:
            add_error_and_reject_case()

        size = physical_max_diameter(component, spacing)
        volume = voxels * prod(spacing) / 1000
        reference = local_organ_ring(component)
        density = density_fact(edited_ct, component, reference, phase)
        texture = texture_fact(edited_ct, component, reference, size)
        location = organ_specific_location(component, organ_mask, affine)
        growth = exophytic_change_evidence(component, original_ct, edited_ct)
```

密度阈值为：

```text
sigma = max(1.4826 × MAD(reference), 5 HU)
threshold = max(10 HU, 2 × sigma)

delta <= -threshold  → hypodense
delta >= +threshold  → hyperdense
otherwise            → isodense / indeterminate according to confidence
```

Couinaud可报告门槛：

```text
8个segment mask全部存在
liver coverage >= 0.80
extra-liver leakage <= 0.10
每个segment largest-component fraction >= 0.98
病灶与至少一个segment有正重叠
```

不满足时回退到粗粒度`liver`，不会默认把零重叠误写成S1。

### 14.6 肾脏位置逻辑

对每个肾病灶独立执行：

1. 选择与病灶重叠最多的肾脏连通组件；没有直接重叠时选择最近组件；
2. 使用NIfTI canonical RAS世界坐标确定left/right；
3. 对该侧肾脏组件做PCA长轴投影；
4. 使用器官投影的2%–98%范围归一化；
5. 将病灶投影映射为upper pole、mid region或lower pole。

因此ROI裁剪不改变左右侧，右肾病灶也不会被病例级`laterality=left`覆盖。

### 14.7 Claim生成和Qwen逻辑

```python
lesions, issues = extract_lesion_facts(case)
claims = claims_from_facts(case, lesions)
baseline = render_report(claims)
validate_report(baseline, claims)

qwen_output = qwen_rewriter(baseline, claims)
validation = validate_report(qwen_output, claims)
if validation.passed:
    report = qwen_output
    report_source = "qwen_validated"
else:
    report = baseline
    report_source = "deterministic_baseline"
    report_warning = rejection_reason
```

`validate_report()`先严格解析`Findings:`与`Impression:`，拒绝空Findings、未知标题、禁用医学概念和意外器官。随后把Findings分句，对claims与句子做一对一最大匹配：每个claim必须匹配一个完整句子，同一句不能重复匹配多个claim，未匹配的额外阳性finding也会被拒绝。

阳性claim的句子必须同时包含其器官、肯定极性、位置、大小、数量、密度和纹理；阴性claim必须绑定其具体器官和位置范围。宽泛的`bilateral renal parenchyma is unremarkable`不能与任一侧阳性病灶共存。

### 14.8 Claim修改逻辑

每个`ClaimMutation`同时保存：

```text
original claim
mutated claim
conflict_type
changed_fields
operator
```

`validate_mutation_scope()`不信任`changed_fields`字符串，而是重新比较两个dataclass的所有字段，并核对：

```text
conflict_type → 允许变化字段集合
conflict_type → 唯一primary field
conflict_type → 允许operator集合
```

存在性修改会清空依附于“病灶存在”的lesion_id、size、density、texture等字段，但保留器官和局部位置范围；这些依附变化被定义在允许集合中。数量修改只改变count，不清空size。

### 14.9 Benchmark审计逻辑

文本source JSON进入Benchmark前执行`audit_source_result()`：

- lesions数量与lesion claims数量一致；
- 每个lesion_id唯一对应claim；
- size、location、laterality、density、texture和exophytic重新与LesionFact比较；
- 原始报告重新通过claim级验证。

每一行写出前执行`audit_text_benchmark_rows()`：

```text
sample_id唯一
subset属于允许集合
candidate_claims存在
candidate_report匹配candidate_claims
Clean行没有字段变化
TextConflict行重新计算单字段mutation
Near行同器官、单病灶、仅一个临床差异
非target claims逐字段不变
```

图像Benchmark还会调用图像审计、检查`production_eligible=True`、计算实际图像SHA-256，并从最终CT重新运行文本事实提取。

## 15. 完整服务器工作流

### 15.1 验证模型资产

```bash
cd /data/my/mmc
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/data/my/mmc \
/data/my/conda-envs/difftumor/bin/python \
  -m mmc_ct.scripts.validate_difftumor_assets \
  --repo-root /data/my/models/abdomen_ct/DiffTumor \
  --weights-root /data/my/models/abdomen_ct/DiffTumor_weights \
  --load-organ liver --device cuda:0
```

### 15.2 建议器官内seed

```bash
PYTHONPATH=/data/my/mmc /data/my/conda-envs/mmc-core/bin/python \
  -m mmc_ct.scripts.suggest_image_seed \
  --ct /path/ct.nii.gz \
  --organ-mask /path/organ_mask.nii.gz \
  --organ-label 1 \
  --target-diameter-mm 18
```

### 15.3 生成DiffTumor候选

```bash
cd /data/my/mmc
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/data/my/mmc \
/data/my/conda-envs/difftumor/bin/python \
  -m mmc_ct.scripts.generate_difftumor_candidates \
  --case-id liver_case_001 \
  --organ liver \
  --ct /path/original_ct.nii.gz \
  --organ-mask /path/liver_mask.nii.gz \
  --organ-label 1 \
  --seed-voxel 120 155 80 \
  --target-diameter-mm 18 \
  --phase portal_venous \
  --candidate-count 6 \
  --repo-root /data/my/models/abdomen_ct/DiffTumor \
  --weights-root /data/my/models/abdomen_ct/DiffTumor_weights \
  --device cuda:0 \
  --source-annotation /path/liver_labels.nii.gz \
  --source-lesion-label "2=nodule" \
  --generated-finding nodule \
  --liver-segment-mask 7=/path/liver_segment_7.nii.gz \
  --output-dir /data/my/mmc/outputs/mmc_ct/image_side/liver_case_001 \
  --benchmark-output /data/my/mmc/outputs/mmc_ct/benchmark/image_cases.jsonl
```

指定`--benchmark-output`后，命令会在同一进程内完成：候选生成、结果保存、从完整原始标注冻结A文本、`mask B = mask A ∪ generated mask`、B完整claims/report审核、单条B+A正式row、A/B NIfTI打包和JSONL最终审计。`--source-annotation`为正式Benchmark必需参数；每个非器官病灶标签都必须用可重复的`--source-lesion-label LABEL=FINDING`映射。阴性A也必须传入原始标注，由空的病灶标签集合证明没有遗漏；不能用单一生成病灶mask代替完整病例证据。如果所有候选失败，命令以非零状态退出，但仍可保留失败审计信息。

### 15.4 调试时单独分析最终图像

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/data/my/mmc \
/data/my/conda-envs/qwen/bin/python \
  -m mmc_ct.scripts.analyze_text_case \
  --case-id liver_case_001 \
  --organ liver \
  --edited-ct /data/my/mmc/outputs/mmc_ct/image_side/liver_case_001/edited_ct.nii.gz \
  --original-ct /path/original_ct.nii.gz \
  --organ-mask /path/liver_labels.nii.gz \
  --organ-labels 1 \
  --source-annotation /path/liver_labels.nii.gz \
  --source-lesion-label "2=nodule" \
  --generated-lesion-mask /data/my/mmc/outputs/mmc_ct/image_side/liver_case_001/full_lesion_mask.nii.gz \
  --generated-finding nodule \
  --phase portal_venous \
  --output /data/my/mmc/outputs/mmc_ct/image_side/liver_case_001/text_facts.json
```

这里必须同时传入完整原始标注A和只含新生成病灶的mask。加载器会按来源分别保留证据并构造完整病例mask B；不能直接把单一生成病灶当成病例。正式Benchmark生产不需要单独运行本节命令，15.3已经在内存中完成同样的构造和审核。

默认调用Qwen。只有确定性调试时使用：

```text
--no-qwen
```

### 15.5 构建文本Benchmark

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/data/my/mmc \
/data/my/conda-envs/qwen/bin/python \
  -m mmc_ct.scripts.build_text_benchmark \
  --facts-dir /path/facts \
  --output /path/benchmark_cases.jsonl \
  --max-conflicts-per-case 8 \
  --max-near-per-case 1
```

### 15.6 本地发布、服务器复核和回滚

本地是唯一开发源，服务器正式目录只接收完整、已通过测试的版本。推荐流程：

```text
本地修改
  → 本地55项测试
  → 生成不含缓存的发布包
  → 上传服务器临时位置
  → 解包到staging目录
  → 服务器55项测试
  → 核对源码清单和SHA-256
  → 原子切换正式目录
  → 正式目录再次测试
  → 真实DiffTumor/Qwen smoke test
```

发布包不得包含：

```text
__pycache__
*.pyc
.pytest_cache
本地虚拟环境
原始CT
模型权重
生成输出
旧版backup/staging目录
```

服务器复核命令：

```bash
cd /data/my/mmc
find mmc_ct -type f \( -name '*.py' -o -name '*.md' -o -name '*.txt' -o -name '*.sh' -o -name '*.ps1' \) \
  -print | sort

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/data/my/mmc \
/data/my/conda-envs/mmc-core/bin/python -m pytest mmc_ct/tests -q

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/data/my/mmc \
/data/my/conda-envs/mmc-core/bin/python -c \
"import mmc_ct; print(mmc_ct.__file__)"
```

最后一条必须指向`/data/my/mmc/mmc_ct/__init__.py`，否则说明`PYTHONPATH`中混入了旧版本。发布前后应保存源码清单和SHA-256；若staging测试失败，不切换正式目录。若正式切换后的真实模型smoke test失败，恢复前一个已验证发布包，而不是在服务器正式目录直接零散修改。

## 16. 3D Slicer查看

将以下文件作为Volume加载：

```text
edited_ct.nii.gz
```

将以下文件作为Segmentation或LabelMap加载：

```text
full_lesion_mask.nii.gz        实际可见gold
planned_lesion_mask.nii.gz     原始计划区域，仅用于审计
lesion_core_mask.nii.gz
actual_change_mask.nii.gz
```

如果只想看原始图像，不看mask：

1. 在Data或Segmentations面板关闭mask左侧眼睛图标；
2. 保留 `edited_ct.nii.gz` 的可见性；
3. 使用CT腹窗，例如level约40、width约350；
4. 同时加载original CT时，可在Red/Yellow/Green视图切换Background Volume进行对照。

## 17. 测试与复核

当前正式版本：

```text
55 tests passed
```

运行方式：

```bash
cd /data/my/mmc
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/data/my/mmc \
/data/my/conda-envs/mmc-core/bin/python -m pytest mmc_ct/tests -q
```

测试覆盖：

- 图像输入、模型身份、provenance和候选隔离；
- 多标签mask、双肾组件和NIfTI几何；
- 均匀病灶、棋盘纹理、部分改变和极端ROI；
- QC重算、错误排序和事后图像篡改；
- 原子保存、路径安全和旧候选清理；
- 图像Benchmark真实路径和claim mutation；
- 双肾左右侧、上中下极和ROI裁剪坐标；
- Couinaud门控、HU密度、纹理和外生证据；
- Qwen幻觉、属性串位、错误器官和否定范围；
- 数量修改保留大小；
- Clean/TextConflict/Near最终审计。

## 18. 已验证真实结果

服务器真实DiffTumor v4样例：

```text
/data/my/mmc/outputs/mmc_ct/image_side/liver_10_integrity_v4
```

结果：

```text
候选数                 4
通过硬门槛             4
selected               candidate_01
visible coverage       99.78%–99.96%
edit outside organ     0
score                   0.678–0.729
```

## 19. 当前明确能力边界

当前正式支持：

```text
肝脏、肾脏、胰腺器官内病灶
DiffTumor 4–8候选生成和自动排序
肾脏左右侧和上/中/下极
通过QC的Couinaud S1–S8
HU密度和纹理
默认Qwen英文报告
Clean、单字段TextConflict和Near Hard Negative
```

当前不自动支持：

```text
外突病灶和器官轮廓重建
真实mass effect和邻近组织形变
胰头/颈/体/尾
S4A/S4B细分
病理类型
良恶性
转移或浸润
真正多期强化曲线
```

这些字段不会交给Qwen猜测，也不会作为自动gold。

GPU底层算子在不同显卡、驱动或CUDA版本之间不能承诺逐比特一致；同一服务器环境中的candidate seed、调用顺序、Python/NumPy/Torch随机状态和DiffTumor并发访问已经隔离。

## 20. 相关详细文档

- `图像侧项目详细解析.md`：图像生成、mask、QC、排序和保存细节；
- `文本侧项目详细解析.md`：事实等级、claim、Qwen、冲突和审计细节；
- `MODEL_SETUP.md`：模型目录与环境安装；
- `腹部CT多模态冲突Benchmark纪要.md`：早期设计决策和范围说明；
- `CONTEXT.md`：供开发者和智能体快速读取的核心约束。

## 21. 一句话总结

当前项目已经形成一条可审计的完整链路：真实DiffTumor负责病灶影像内容，计划mask只定义位置，自动QC从实际数组重新选择候选，文本侧从最终可见病灶重新提取claim，Qwen只负责自然英文表达，所有图像、文本和冲突样本在进入Benchmark前再次通过确定性门控。
