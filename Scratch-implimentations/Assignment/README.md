# KNN Regressor from Scratch

A K-Nearest Neighbours regressor written in plain Python, without scikit-learn.

## What is KNN Regression?

KNN regression predicts a **continuous value** by finding the `k` closest training points and taking the **average** of their target values.

## Steps

1. Compute the distance from the test point to every training point.
2. Sort by distance and pick the `k` nearest.
3. Return the average of their targets.

**Euclidean distance:** d = √( Σ (aᵢ − bᵢ)² )

## Data

```python
X_train = [[1], [2], [3], [4], [5]]
y_train = [2, 4, 6, 8, 10]
X_test  = [[1.5], [3.5], [6]]
```

## Code

```python
import math

# Euclidean distance between two points
def euclidean(a, b):
    total = 0
    for i in range(len(a)):
        total += (a[i] - b[i]) ** 2
    return math.sqrt(total)

# predict value for one point
def predict(X_train, y_train, point, k):
    distances = []
    for i in range(len(X_train)):
        d = euclidean(X_train[i], point)
        distances.append((d, y_train[i]))

    distances.sort(key=lambda item: item[0])
    neighbours = distances[:k]

    total = 0
    for d, value in neighbours:
        total += value
    return total / k

X_train = [[1], [2], [3], [4], [5]]
y_train = [2, 4, 6, 8, 10]
X_test = [[1.5], [3.5], [6]]
k = 3

for point in X_test:
    result = predict(X_train, y_train, point, k)
    print("Input:", point, "-> Prediction:", result)
```

## How to Run

Save the code as `knn.py`, then run:

```bash
python knn.py
```

## Output (k = 3)

```
Input: [1.5] -> Prediction: 4.0
Input: [3.5] -> Prediction: 6.0
Input: [6] -> Prediction: 8.0
```

## Working

| Test input | Nearest X | Targets | Average |
|---|---|---|---|
| 1.5 | 1, 2, 3 | 2, 4, 6 | 4.0 |
| 3.5 | 3, 4, 2 | 6, 8, 4 | 6.0 |
| 6 | 5, 4, 3 | 10, 8, 6 | 8.0 |

## Observations

- **Tie at 3.5:** X = 2 and X = 5 are both 1.5 away. The code keeps the one listed first (X = 2). Choosing X = 5 would give 8.0.
- **Outside the training range:** the data follows y = 2x, so 6 should give 12. KNN gives 8.0 because it only averages known targets.
- **Choosing k:** a small k is sensitive to noise, while a large k smooths too much.
