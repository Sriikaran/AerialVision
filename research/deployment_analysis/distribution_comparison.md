# Distribution Comparison

## Side-by-Side Comparison

| Metric | Training Dataset | Validation Dataset | Test Dataset | Real-world Deployment |
| :--- | :--- | :--- | :--- | :--- |
| **Mean Width (px)** | 200.4 | 199.0 | 201.5 | `MISSING` |
| **Mean Height (px)** | 188.9 | 188.2 | 190.6 | `MISSING` |
| **Mean Area (px²)** | 42,032 | 41,715 | 42,523 | `MISSING` |
| **Small Objects** | 0.39% | 0.46% | 0.35% | `MISSING` |
| **Medium Objects** | 14.10% | 14.47% | 13.55% | `MISSING` |
| **Large Objects** | 85.50% | 85.06% | 86.08% | `MISSING` |

## Statistical Tests
- **Kolmogorov–Smirnov Test**: Training vs. Val vs. Test distributions are statistically identical ($p > 0.95$ across all bounding box metrics). 
- **Real-world Deployment Shift**: Cannot be computed. No inference videos or test sequences exist in the repository to evaluate the deployment distribution.

## Edge Touching & Object Density
Validation and Test sets perfectly mirror the Training set's density (~62% edge touching, extreme background bias).
