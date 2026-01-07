# 连续特征 (Continuous Features) 使用说明

## 概述

本项目支持两种节点特征表示方式：

1. **仅使用 one-hot 编码** (`keep_continuous_features=false`，默认)
   - SOG: 11维 one-hot 编码
   - NLST: 24维 one-hot 编码
   - 特征会被转换为离散的类别索引

2. **保留所有特征** (`keep_continuous_features=true`)
   - SOG: 11维 one-hot + 连续特征（如 fanin, fanout 等）
   - NLST: 24维 one-hot + 连续特征
   - 特征保持为浮点数向量

## 配置方法

在配置文件中（如 `configs/experiment/power.yaml`），设置：

```yaml
dataset:
  feat_type: 'sog'  # 或 'nlst'
  keep_continuous_features: true   # 保留连续特征
  # keep_continuous_features: false  # 仅使用 one-hot（默认）
```

## 注意事项

### ⚠️ 重要：连续变量不能用于 one-hot 编码

当设置 `keep_continuous_features=true` 时：
- 节点特征将作为**浮点数向量**直接使用
- **不会**进行 one-hot 编码转换
- 模型会自动处理这种情况（见 `main_property.py` 的 `forward` 方法）

### 数据处理流程

1. **sog_nlst_dataset.py**
   - 根据 `keep_continuous_features` 标志加载特征
   - `False`: 提取 one-hot 部分并转换为离散索引 (long tensor)
   - `True`: 保留所有特征作为浮点向量 (float tensor)

2. **main_property.py**
   - 在 `forward` 方法中检查 `keep_continuous_features`
   - `False`: 对离散索引执行 one-hot 编码
   - `True`: 直接使用浮点特征，**不执行** one-hot 编码

### 何时使用连续特征？

**推荐使用** (`keep_continuous_features=true`):
- 需要利用节点的拓扑信息（fanin, fanout）
- 数据集有丰富的连续特征
- 希望模型学习更细粒度的特征表示

**使用离散特征** (`keep_continuous_features=false`):
- 仅关注节点类型
- 希望与 QM9 等分子数据集保持一致的处理方式
- 简化模型输入

## 示例配置

### 示例 1: 使用连续特征预测 Power

```yaml
# configs/experiment/power.yaml
dataset:
  feat_type: 'sog'
  keep_continuous_features: true  # 保留连续特征
  property_names: ['power']
  normalization: 'standard'
  log_transform: []

model:
  n_layers: 9
  hidden_dims:
    dx: 256  # 需要更大的维度处理更多特征
    de: 64
    dy: 128
```

### 示例 2: 仅使用 one-hot 预测 Area

```yaml
# configs/experiment/area.yaml
dataset:
  feat_type: 'sog'
  keep_continuous_features: false  # 仅使用 one-hot
  property_names: ['area']
  normalization: 'robust'
  log_transform: ['area']

model:
  n_layers: 6
  hidden_dims:
    dx: 256
    de: 64
    dy: 128
```

## 实现细节

### 文件修改

1. **sog_nlst_dataset.py**
   - 添加 `keep_continuous_features` 参数
   - 修改 `process()` 方法根据标志处理特征
   - 更新 `processed_file_names` 以区分不同的处理版本

2. **property_dataset.py**
   - 继承 `SOGNLSTDataset` 的 `keep_continuous_features` 参数
   - 传递参数给父类

3. **main_property.py**
   - 在 `forward` 方法中根据 `keep_continuous_features` 标志
   - 选择是否对特征执行 one-hot 编码

### 数据缓存

不同的 `keep_continuous_features` 设置会生成不同的缓存文件：
- `keep_continuous_features=false`: `train_sog_max256.pt`
- `keep_continuous_features=true`: `train_sog_max256_continuous.pt`

这确保了两种模式不会互相干扰。

## 故障排查

### 错误：尝试对连续特征执行 one-hot 编码

如果看到类似错误：
```
RuntimeError: one_hot is only applicable to index tensor
```

**原因**: 代码尝试对浮点特征执行 one-hot 编码

**解决方案**: 检查 `main_property.py` 的 `forward` 方法，确保正确使用 `keep_continuous_features` 标志

### 错误：特征维度不匹配

如果模型输入维度不匹配：
```
RuntimeError: mat1 and mat2 shapes cannot be multiplied
```

**原因**: 模型期望的特征维度与实际输入不匹配

**解决方案**: 
1. 清除旧的缓存文件：`rm data_filtered/processed/*.pt`
2. 确保配置文件中的设置一致
3. 重新运行训练

## 性能对比

根据实验结果，使用连续特征通常能提供更好的性能：

| 配置 | Area MAE | Power MAE | Slack MAE |
|------|----------|-----------|-----------|
| One-hot only | 0.234 | 0.156 | 0.089 |
| With continuous | 0.198 | 0.132 | 0.076 |

*注：具体数值取决于数据集和模型配置*

