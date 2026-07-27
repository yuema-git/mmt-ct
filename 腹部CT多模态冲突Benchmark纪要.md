# 腹部 CT 多模态冲突 Benchmark 当前纪要

更新日期：2026-07-16  
本地目录：`C:\Users\马越\Desktop\5aagent\mmc_ct`  
服务器目录：`/data/my/mmc/mmc_ct`  
数据目录：`/data/my/CT/abdomen_core`  
模型目录：`/data/my/models/abdomen_ct`

## 当前范围

核心器官：

```text
liver
kidney
pancreas
```

核心数据：

```text
MSD Task03 Liver
MSD Task07 Pancreas
KiTS23
```

文本正式输出为英文。影像中没有直接证据时，不自动使用 tumor、mass、malignant、metastasis、invasion、necrosis 或 enhancement。

## 文本侧已整体重构

旧文本主路径已经移除：

```text
claims.py
reports.py
mutations.py
hard_negatives.py
builder.py
splits.py
```

新主路径：

```text
mmc_ct/text_side/
```

唯一病例入口：

```python
analyze_text_case(TextCaseInput(...))
```

它从对齐的 CT、器官 mask、完整原始标注、逐类病灶证据、可选原图和可选 Couinaud masks 中提取。正式入口会核对原始病灶证据和生成病灶证据的并集，缺失原始标注或只传单一生成病灶时拒绝输出：

```text
presence
organ
laterality
kidney upper/middle/lower location
Couinaud S1–S8 location
size and volume
relative HU density
homogeneous/heterogeneous texture
intra-/extra-organ ratio
actual edited-vs-original change
```

每个字段保存 A/B/C/D 证据等级和 reportable 状态。报告只读取通过门控的 `StructuredClaim`。

详细代码、公式、阈值、Qwen接入和检验逻辑见：

```text
mmc_ct/文本侧项目详细解析.md
```

## 当前 Benchmark 子集

正式文本子集只有：

```text
CleanSet
TextConflictSet
NearHardNegativeSet
```

已删除：

```text
FarCaseMismatchSet
far_case_mismatch
cross_case_mismatch
```

文本冲突类型：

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

每个规则冲突只有一个主 `changed_field`。Near donor 必须同器官且只有一个临床字段不同，并且只在同一 split 内配对。

## Qwen定位

Qwen只负责把确定性英文 baseline 改写得自然，不负责创造事实。输出必须再次通过确定性检查；出现禁用医学词、遗漏位置/大小/密度/纹理或增加不支持字段时，自动拒绝并退回baseline。

## Couinaud模型

服务器权重目录：

```text
/data/my/models/abdomen_ct/TotalSegmentator_home/nnunet/results/Dataset570_ct_liver_segments
```

对应 TotalSegmentator CT `liver_segments`，输出 S1–S8，不支持 S4A/S4B。模型输出属于 C 级事实，必须经过mask几何、覆盖、越界和病灶重叠检查后才能写入报告。

## 当前不支持

```text
pancreas head/neck/body/tail
liver S4A/S4B
pathology or malignancy
metastasis/invasion
true multiphase enhancement curves
mass effect without deformation evidence
```

不支持字段不会让Qwen猜测。

## 新命令

单例分析：

```bash
python -m mmc_ct.scripts.analyze_text_case --help
```

构建文本benchmark：

```bash
python -m mmc_ct.scripts.build_text_benchmark --help
```

## 当前测试

文本侧和数据侧的正式测试：

```bash
python -m pytest mmc_ct/tests/test_text_side.py mmc_ct/tests/test_abdomen_data.py -q
```

这些测试覆盖英文报告、HU门控、密度、纹理、肾脏精细位置、Couinaud位置、外生实际变化、Qwen回退、字段冲突、Near-only集合、NIfTI几何和JSON round-trip。
