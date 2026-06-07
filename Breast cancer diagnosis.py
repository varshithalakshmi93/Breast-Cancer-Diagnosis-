# ──────────────────────────────────────────────
# 4. FEATURE SELECTION + IMPROVED MODELS
# ──────────────────────────────────────────────

from sklearn.feature_selection import SelectKBest, f_classif

# Select Top 15 Important Features
selector = SelectKBest(score_func=f_classif, k=15)

X_train_fs = selector.fit_transform(X_train_s, y_train)
X_test_fs = selector.transform(X_test_s)

print("\n[4] Training Optimized Models")

models = {
    "Logistic Regression": LogisticRegression(
        C=10,
        max_iter=10000,
        solver="lbfgs",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=500,
        max_depth=10,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    ),

    "SVM": SVC(
        C=10,
        gamma="scale",
        kernel="rbf",
        probability=True,
        random_state=42
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=3,
        weights="distance",
        metric="minkowski"
    ),
}

cv = StratifiedKFold(
    n_splits=10,
    shuffle=True,
    random_state=42
)

results = {}

print(f"\n{'Model':<22} {'Acc':>7} {'F1':>7} {'Prec':>7} {'Recall':>7} {'AUC':>7}")

for name, model in models.items():

    model.fit(X_train_fs, y_train)

    y_pred = model.predict(X_test_fs)
    y_prob = model.predict_proba(X_test_fs)[:, 1]

    cv_scores = cross_val_score(
        model,
        X_train_fs,
        y_train,
        cv=cv,
        scoring="accuracy"
    )

    results[name] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "cv_mean": cv_scores.mean(),
        "cv_std": cv_scores.std(),
        "cm": confusion_matrix(y_test, y_pred),
        "fpr": roc_curve(y_test, y_prob)[0],
        "tpr": roc_curve(y_test, y_prob)[1],
        "model": model,
        "y_pred": y_pred
    }

    print(
        f"{name:<22} "
        f"{results[name]['accuracy']:.4f} "
        f"{results[name]['f1']:.4f} "
        f"{results[name]['precision']:.4f} "
        f"{results[name]['recall']:.4f} "
        f"{results[name]['roc_auc']:.4f}"
    )
