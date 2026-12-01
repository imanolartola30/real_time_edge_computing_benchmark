## Model Comparison

| Model                           |   Test_Accuracy_% |   Macro_F1_% |
|:--------------------------------|------------------:|-------------:|
| 1. Random Forest                |             95.19 |        95.2  |
| 2. Convolutional Neural Network |             97.04 |        97.04 |

## Per-Class CNN Test Metrics

| Defect_Class    |   Precision |   Recall |   F1_Score |   Test_Samples |
|:----------------|------------:|---------:|-----------:|---------------:|
| crazing         |       0.957 |    1     |      0.978 |             45 |
| inclusion       |       0.898 |    0.978 |      0.936 |             45 |
| patches         |       1     |    1     |      1     |             45 |
| pitted_surface  |       0.976 |    0.911 |      0.943 |             45 |
| rolled-in_scale |       1     |    1     |      1     |             45 |
| scratches       |       1     |    0.933 |      0.966 |             45 |
