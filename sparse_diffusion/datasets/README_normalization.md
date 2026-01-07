# Property Prediction Dataset Normalization

This document explains the normalization features added to `PropertyPredictionDataset`.

## ⚠️ **CRITICAL: Evaluation Metrics are Denormalized**

**All evaluation metrics (MAE, RMSE, R², Pearson, etc.) are computed on the ORIGINAL scale** after denormalization:

- ✅ **Training loss**: Computed on normalized values (for training stability)
- ✅ **Validation/Test metrics**: Computed on **denormalized** values (for interpretability)

This ensures that:
1. Reported metrics are meaningful and directly interpretable
2. Results are comparable to baseline implementations
3. MAE/RMSE values reflect actual prediction errors in the original units

**Implementation**: See `main_property.py` - `validation_step()` and `test_step()` automatically call `dataset.inverse_transform_labels()` before computing metrics.

## Overview

The property prediction task often deals with labels that have very different scales:
- **Area**: Can range from 100 to 10,000+ (orders of magnitude difference)
- **Power**: Can range from 0.001 to 0.1 (orders of magnitude difference)
- **Slack**: Typically already normalized to [0,1] range

Without normalization, the model may struggle to learn effectively due to scale differences.

## Normalization Options

### 1. Scaler Types

- **`'standard'`**: Z-score normalization (mean=0, std=1)
  - Best for: Normally distributed data
  - Formula: `(x - mean) / std`

- **`'minmax'`**: Min-Max scaling to [0,1]
  - Best for: Bounded data, preserving relationships
  - Formula: `(x - min) / (max - min)`

- **`'robust'`**: Median and IQR based scaling
  - Best for: Data with outliers (like area values)
  - Formula: `(x - median) / IQR`

### 2. Log Transformation

Apply log transformation before normalization for properties with exponential distributions:

```python
# Add small epsilon to avoid log(0)
transformed = log(original + 1e-8)
```

**Recommended for**: `area`, `power`

## Configuration Examples

### Basic Usage
```yaml
dataset:
  normalization: 'robust'        # Same scaler for all properties
  log_transform: ['area', 'power']
```

### Per-Property Control
```yaml
dataset:
  normalization:
    area: 'robust'      # Outlier-resistant
    power: 'standard'   # Z-score normalization
    slack: null         # No normalization
  log_transform: ['area', 'power']
```

### No Normalization
```yaml
dataset:
  normalization: null
  log_transform: []
```

## Usage in Code

### Training
```python
# Scalers are fitted only on training data
dataset = PropertyPredictionDataset(split='train', ...)
```

### Validation/Test
```python
# Uses pre-fitted scalers from training
dataset = PropertyPredictionDataset(split='val', ...)
```

### Prediction and Evaluation
```python
# Get normalized predictions
predictions = model(batch)

# Convert back to original scale for evaluation
original_scale_predictions = dataset.inverse_transform_labels(predictions)

# Evaluate on original scale
loss = criterion(original_scale_predictions, batch.labels)
```

## Implementation Details

### Fitting Strategy
- Scalers are **only fitted on training data** to prevent data leakage
- Validation and test sets use the training scalers for transformation
- This ensures realistic evaluation scenarios

### Inverse Transformation
The `inverse_transform_labels()` method handles:
1. Inverse scaler transformation
2. Inverse log transformation (if applied)

### Scaler Storage
- Fitted scalers are stored in `dataset.scalers[property_name]`
- Access scaler statistics with `dataset.get_scaler_stats(property_name)`

## Recommendations

### For Area Prediction
```yaml
normalization: 'robust'
log_transform: ['area']
```
- Robust scaling handles area outliers well
- Log transform compresses large scale differences

### For Power Prediction
```yaml
normalization: 'standard'
log_transform: ['power']
```
- Standard normalization is statistically sound
- Log transform handles exponential power distributions

### For Slack Prediction
```yaml
normalization: null
log_transform: []
```
- Slack is typically already in [0,1] range
- No transformation needed

### For Multi-Property Prediction
```yaml
normalization:
  area: 'robust'
  power: 'standard'
  slack: null
log_transform: ['area', 'power']
```
- Tailored normalization per property
- Maintains relative scales within each property

## Quick Reference for Config Files

### Area Prediction (area.yaml)
**Recommended**: `normalization: 'robust'` + `log_transform: ['area']`
**Alternative**: `normalization: 'standard'` + `log_transform: ['area']`

### Power Prediction (power.yaml)
**Recommended**: `normalization: 'robust'` + `log_transform: ['power']`
**Alternative**: `normalization: 'standard'` + `log_transform: ['power']`

### Slack Prediction (slack.yaml)
**Recommended**: `normalization: 'minmax'` + `log_transform: []`
**Alternative**: `normalization: 'standard'` + `log_transform: []`

## Switching Between Options

To change normalization in any config file:

1. **Uncomment** the desired `normalization:` line
2. **Comment out** the current `normalization:` line
3. **Uncomment** or modify `log_transform:` as needed

Example - switching area.yaml to standard normalization:
```yaml
# Change this line:
normalization: 'robust'   # Comment out

# To this line:
# normalization: 'robust'   # Keep commented
normalization: 'standard'  # Uncomment this
# normalization: 'minmax'    # Keep commented
# normalization: null        # Keep commented
```
