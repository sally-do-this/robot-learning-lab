
import numpy as np
from itertools import combinations_with_replacement


# ==========================================
# 1. 加载数据
# ==========================================

dataset = np.load("09_residual_dataset.npz")

X = dataset["X"]
Y = dataset["Y"]

print("X shape:", X.shape)
print("Y shape:", Y.shape)


# ==========================================
# 2. 划分数据集
# ==========================================

rng = np.random.default_rng(42)

indices = rng.permutation(len(X))

n_train = int(len(X) * 0.7)
n_val = int(len(X) * 0.15)

train_idx = indices[:n_train]

val_idx = indices[
    n_train:n_train + n_val
]

test_idx = indices[
    n_train + n_val:
]

X_train = X[train_idx]
Y_train = Y[train_idx]

X_val = X[val_idx]
Y_val = Y[val_idx]

X_test = X[test_idx]
Y_test = Y[test_idx]

print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)


# ==========================================
# 3. 输入标准化
# ==========================================

# 只能使用训练集计算均值和标准差

x_mean = X_train.mean(axis=0)
x_std = X_train.std(axis=0) + 1e-8

X_train = (X_train - x_mean) / x_std
X_val = (X_val - x_mean) / x_std
X_test = (X_test - x_mean) / x_std


# ==========================================
# 4. 构造多项式特征
# ==========================================

def polynomial_features(X, degree):

    # 常数项，对应偏置
    features = [np.ones(len(X))]

    for d in range(1, degree + 1):

        combinations = (
            combinations_with_replacement(
                range(X.shape[1]), d
            )
        )

        for combo in combinations:

            feature = np.prod(
                X[:, list(combo)],
                axis=1
            )

            features.append(feature)

    return np.column_stack(features)


# ==========================================
# 5. 评价指标
# ==========================================

def rmse(prediction, target):

    return np.sqrt(
        np.mean((prediction - target) ** 2)
    )


def joint_rmse(prediction, target):

    return np.sqrt(
        np.mean(
            (prediction - target) ** 2,
            axis=0
        )
    )


# ==========================================
# 6. 训练不同复杂度的模型
# ==========================================

results = []
models = {}

for degree in [0, 1, 2, 3]:

    print("\n" + "=" * 45)
    print("Polynomial degree:", degree)
    print("=" * 45)

    Phi_train = polynomial_features(
        X_train, degree
    )

    Phi_val = polynomial_features(
        X_val, degree
    )

    # 最小二乘法学习参数
    W, _, rank, _ = np.linalg.lstsq(
        Phi_train,
        Y_train,
        rcond=None
    )

    train_pred = Phi_train @ W
    val_pred = Phi_val @ W

    train_error = rmse(
        train_pred, Y_train
    )

    val_error = rmse(
        val_pred, Y_val
    )

    print("Feature count:", Phi_train.shape[1])
    print("Parameter count:", W.size)
    print("Matrix rank:", rank)

    print("Train RMSE:", train_error)
    print("Validation RMSE:", val_error)

    print("Validation RMSE per joint:")
    print(np.round(
        joint_rmse(val_pred, Y_val), 6
    ))

    results.append([
        degree,
        W.size,
        train_error,
        val_error
    ])

    models[degree] = W

    np.savez(
        f"09_regression_degree_{degree}.npz",
        W=W,
        degree=degree,
        x_mean=x_mean,
        x_std=x_std
    )


# ==========================================
# 7. 根据验证集选择模型
# ==========================================

results = np.asarray(results)

best_index = np.argmin(results[:, 3])
best_degree = int(results[best_index, 0])

print("\n========== Model comparison ==========")

for row in results:

    print(
        f"Degree: {int(row[0])}"
        f" | Parameters: {int(row[1])}"
        f" | Train RMSE: {row[2]:.6f}"
        f" | Val RMSE: {row[3]:.6f}"
    )

print("\nBest degree:", best_degree)


# ==========================================
# 8. 最终测试
# ==========================================

W = models[best_degree]

Phi_test = polynomial_features(
    X_test, best_degree
)

test_pred = Phi_test @ W

print("\n========== Final test ==========")

print("Test RMSE:", rmse(
    test_pred, Y_test
))

print("Test RMSE per joint:")

print(np.round(
    joint_rmse(test_pred, Y_test), 6
))

# 不补偿残差时的基线

zero_error = rmse(
    np.zeros_like(Y_test),
    Y_test
)

print("Zero compensation RMSE:",
      zero_error)

print("\nFirst test sample:")

print("Actual residual:")
print(np.round(Y_test[0], 6))

print("Predicted residual:")
print(np.round(test_pred[0], 6))

np.savez(
    "09_regression_results.npz",
    results=results,
    best_degree=best_degree,
    test_indices=test_idx,
    test_prediction=test_pred,
    test_target=Y_test
)

print("\nModels and results saved.")
