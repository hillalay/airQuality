from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from runtime_reporting import save_runtime_summary_and_plot

CLASS_NAME_MAP = {
    0: "Good",
    1: "Moderate",
    2: "Unhealthy for Sensitive Groups",
    3: "Unhealthy",
    4: "Very Unhealthy",
    5: "Hazardous",
}

# Sayısal etiketleri raporda okunur sınıf adlarına çevirmek için tutuyorum.
# bu kolonları model girdisi olarak kullanmamalıyız.
# Çünkü air_quality_label zaten PM2.5'ten geliyor; kalırsa modele cevabı göstermiş oluruz.
LEAKAGE_COLUMNS = ["PM2.5", "air_quality_class", "air_quality_label"]


def parse_args() -> argparse.Namespace:
    # Komut satırından gelen ayarları burada topluyorum; böylece deneyi tekrar çalıştırmak kolay oluyor.
    parser = argparse.ArgumentParser(
        description="Run PM2.5-derived air quality classification experiments."
    )
    parser.add_argument(
        "--input",
        default="data/processed/air_quality_with_classes.csv",
        help="Path to input CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/classification",
        help="Directory where experiment outputs will be saved.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test split ratio (default: 0.2 = 20%%).",
    )
    parser.add_argument(
        "--tree-estimators",
        type=int,
        default=100,
        help="Number of trees for RandomForest and ExtraTrees (default: 100).",
    )
    parser.add_argument(
        "--tree-max-depth",
        type=int,
        default=20,
        help="Maximum tree depth for RandomForest and ExtraTrees (default: 20).",
    )
    parser.add_argument(
        "--tree-jobs",
        type=int,
        default=1,
        help="Parallel jobs for tree models. Use 1 to reduce RAM usage (default: 1).",
    )
    return parser.parse_args()


def detect_temporal_sort_columns(df: pd.DataFrame) -> list[str]:
    """
    Satırları zamana göre nasıl sıralayacağımı burada seçiyorum.

    Önce year/month/day/hour gibi klasik kolonlara bakıyorum.
    Onlar yoksa date/time gibi görünen kolonları deniyorum.
    Hiçbiri olmazsa mevcut sırayı zaman sırası kabul ediyorum.
    """
    ordered_time_parts = ["year", "month", "day", "hour", "minute", "second"]
    present_time_parts = [
        col for col in ordered_time_parts if col in df.columns]
        #Dataset içinde hangileri varsa onları seçiyor.

    if present_time_parts:
        return present_time_parts  #Eğer year, month, day, hour varsa bunları kullanıyor.

    datetime_keywords = ("date", "time", "timestamp", "datetime")
    candidate_cols = [
        col for col in df.columns if any(key in col.lower() for key in datetime_keywords)
    ]

    for col in candidate_cols:
        parsed = pd.to_datetime(df[col], errors="coerce")
        success_ratio = parsed.notna().mean()
        if success_ratio >= 0.8:
            return [col]

    return []


def chronological_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    # Rastgele bölmek yerine ilk kısmı eğitim, son kısmı test yapıyorum 
    split_idx = int(len(X) * (1.0 - test_size)) #Train-test ayrım noktasını buluyor.
    return X.iloc[:split_idx], X.iloc[split_idx:], y.iloc[:split_idx], y.iloc[split_idx:]  #Veriyi kronolojik olarak ayırıyor.


def build_class_distribution(y_true: pd.Series, y_pred: np.ndarray) -> pd.DataFrame:
    # Gerçekteki sınıf dağılımı ile modelin tahmin ettiği dağılımı karşılaştırmak için.
    true_counts = y_true.value_counts()
    pred_counts = pd.Series(y_pred).value_counts()
    total_true = len(y_true)
    total_pred = len(y_pred)

    rows = []
    for label in sorted(CLASS_NAME_MAP.keys()):
        actual_count = int(true_counts.get(label, 0))
        predicted_count = int(pred_counts.get(label, 0))
        rows.append(
            {
                "class": CLASS_NAME_MAP[label],
                "actual_count": actual_count,
                "actual_percent": round((actual_count / total_true) * 100, 2),
                "predicted_count": predicted_count,
                "predicted_percent": round((predicted_count / total_pred) * 100, 2),
            }
        )

    return pd.DataFrame(rows)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer: # feature’ları modele uygun hale getiriyor.
    
    numeric_columns = X.select_dtypes(include=[np.number]).columns.tolist() #sayısal kolonları buluyor
    categorical_columns = [
        col for col in X.columns if col not in numeric_columns] #kategorik kolonları buluyor

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),#Eksik sayısal değerleri medyanla dolduruyor.
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")), #Eksik kategorik değerleri en sık görülen değerle dolduruyor.
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_columns),
            ("cat", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )


def run_experiments(  
    df: pd.DataFrame,
    output_dir: Path,
    test_size: float,
    tree_estimators: int,
    tree_max_depth: int,
    tree_jobs: int,
) -> pd.DataFrame:
    if "air_quality_label" not in df.columns:
        raise ValueError(
            "The target column 'air_quality_label' was not found in the dataset.")

    # Zaman kolonları varsa sıraya sokuyorum, yoksa dosyadaki mevcut sırayı koruyorum.
    sort_columns = detect_temporal_sort_columns(df)
    if sort_columns:
        print(f"Chronological split enabled. Sorting by: {sort_columns}")
        df = df.sort_values(sort_columns).reset_index(drop=True)
    else:
        # Tarih kolonu bulamazsam da çalışmayı durdurmuyorum elimdeki sırayı zaman akışı gibi kabul ediyorum.
        print(
            "No explicit datetime column found. Using current row order as time sequence.")

    # Hedef kolonunu ayrı alıyorum bundan sonrası sadece modeli besleyecek özelliklerle devam ediyor.
    y = df["air_quality_label"].copy()

    # Eğitime geçmeden önce data leakage yapabilecek kolonları feature'dan çıkarıyorum.
    feature_drop_columns = [
        col for col in LEAKAGE_COLUMNS if col in df.columns]
    X = df.drop(columns=feature_drop_columns)

    bool_cols = X.select_dtypes(include=["bool"]).columns.tolist()
    if bool_cols:
        # Bazı modeller bool değerleri sevmediği için True/False'u 1/0'a çeviriyorum.
        print(f"Converting boolean feature columns to 0/1: {bool_cols}")
        X[bool_cols] = X[bool_cols].astype(int)

    X_train, X_test, y_train, y_test = chronological_train_test_split(
        X, y, test_size=test_size)

    # Ön işleyiciyi sadece eğitim verisine göre kuruyorum test verisinden bilgi sızmasın.
    preprocessor = build_preprocessor(X_train)

    
    models = {
        "LogisticRegression": LogisticRegression(max_iter=2000, n_jobs=None),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=tree_estimators,
            max_depth=tree_max_depth,
            random_state=42,
            n_jobs=tree_jobs,
        ),
        "ExtraTreesClassifier": ExtraTreesClassifier(
            n_estimators=tree_estimators,
            max_depth=tree_max_depth,
            random_state=42,
            n_jobs=tree_jobs,
        ),
        "GradientBoostingClassifier": GradientBoostingClassifier(random_state=42),
        "HistGradientBoostingClassifier": HistGradientBoostingClassifier(random_state=42),
    }

    output_dir.mkdir(parents=True, exist_ok=True)

    results_rows: list[dict[str, float | str | None]] = []

    for model_name, model in models.items():
        # Aynı veriyle modelleri tek tek deniyorum sonuçları karşılaştırmak için.
        print(f"\nRunning model: {model_name}")

        pipeline = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", model),
            ]
        )

        train_start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        training_time = time.perf_counter() - train_start #Model eğitiliyor ve eğitim süresi ölçülüyor.

        # Tahmin süresini de ölçüyorum; bazı modeller iyi sonuç verse bile çok yavaş olabilir.
        test_start = time.perf_counter()
        y_pred = pipeline.predict(X_test)
        testing_time = time.perf_counter() - test_start
        runtime_seconds = training_time + testing_time

        # Macro metrikler her sınıfa eşit davranıyor, weighted metrikler ise sınıf büyüklüklerini hesaba katıyor.
        accuracy = accuracy_score(y_test, y_pred)
        macro_precision = precision_score(
            y_test, y_pred, average="macro", zero_division=0)
        macro_recall = recall_score(
            y_test, y_pred, average="macro", zero_division=0)
        macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

        weighted_precision = precision_score(
            y_test, y_pred, average="weighted", zero_division=0
        )
        weighted_recall = recall_score(
            y_test, y_pred, average="weighted", zero_division=0)
        weighted_f1 = f1_score(
            y_test, y_pred, average="weighted", zero_division=0)

        roc_auc_value: float | None = None
        try:
            # Model olasılık üretebiliyorsa ROC-AUC'u da hesaplıyorum; üretemezse boş bırakıyorum.
            if hasattr(pipeline, "predict_proba"):
                y_proba = pipeline.predict_proba(X_test)
                roc_auc_value = float(
                    roc_auc_score(
                        y_test,
                        y_proba,
                        multi_class="ovr",
                        average="macro",
                    )
                )
        except Exception:
            roc_auc_value = None

        # Karışıklık matrisini CSV olarak kaydediyorum.
        label_order = sorted(CLASS_NAME_MAP.keys())
        cm = confusion_matrix(y_test, y_pred, labels=label_order)
        cm_df = pd.DataFrame(
            cm,
            index=[f"true_{CLASS_NAME_MAP[label]}" for label in label_order],
            columns=[f"pred_{CLASS_NAME_MAP[label]}" for label in label_order],
        )
        cm_df.to_csv(
            output_dir / f"confusion_matrix_{model_name}.csv", index=True)

        # Sınıflandırma raporunu TXT olarak kaydediyorum.
        class_report = classification_report(
            y_test,
            y_pred,
            labels=label_order,
            target_names=[CLASS_NAME_MAP[label] for label in label_order],
            zero_division=0,
        )
        (output_dir / f"classification_report_{model_name}.txt").write_text(
            class_report,
            encoding="utf-8",
        )

        class_distribution = build_class_distribution(y_test, y_pred)
        class_distribution.to_csv(
            output_dir / f"class_distribution_{model_name}.csv", index=False
        )

        # Bu modelin metrik satırını listeye ekliyorum.
        results_rows.append(
            {
                "model": model_name,
                "train_rows": int(len(X_train)),
                "test_rows": int(len(X_test)),
                "training_time_sec": float(training_time),
                "testing_time_sec": float(testing_time),
                "runtime_seconds": float(runtime_seconds),
                "accuracy": float(accuracy),
                "macro_precision": float(macro_precision),
                "macro_recall": float(macro_recall),
                "macro_f1": float(macro_f1),
                "weighted_precision": float(weighted_precision),
                "weighted_recall": float(weighted_recall),
                "weighted_f1": float(weighted_f1),
                "roc_auc_ovr_macro": roc_auc_value,
            }
        )

        # Ağaç tabanlı modeller için feature importance kaydediyorum.
        if model_name in {"RandomForestClassifier", "ExtraTreesClassifier"}:
            model_step = pipeline.named_steps["model"] #Modelin hangi feature’ları daha önemli gördüğünü alıyor.
            
            preprocess_step = pipeline.named_steps["preprocess"]
            transformed_feature_names = preprocess_step.get_feature_names_out()

            fi_df = pd.DataFrame(
                {
                    "feature": transformed_feature_names,
                    "importance": model_step.feature_importances_,
                    "model": model_name,
                }
            ).sort_values("importance", ascending=False)
            fi_df.to_csv(
                output_dir / f"feature_importance_{model_name}.csv", index=False
            )

    results_df = pd.DataFrame(results_rows).sort_values(
        "macro_f1", ascending=False)
    return results_df


def main() -> None:
    # Dosya çalıştırılınca bütün akışı buradan başlatıyorum.
    args = parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_csv(input_path)

    results_df = run_experiments(
        df=df,
        output_dir=output_dir,
        test_size=args.test_size,
        tree_estimators=args.tree_estimators,
        tree_max_depth=args.tree_max_depth,
        tree_jobs=args.tree_jobs,
    )

    results_path = output_dir / "classification_results.csv"
    results_df.to_csv(results_path, index=False)
    save_runtime_summary_and_plot(extra_result_dirs=[output_dir])

    best_row = results_df.iloc[0]
    # En iyi modeli macro F1'a göre seçiyorum, çünkü sınıflar dengesiz olunca accuracy tek başına yanıltabiliyor.
    print("\nBest model by macro F1-score:")
    print(
        f"{best_row['model']} | macro_f1={best_row['macro_f1']:.4f} | "
        f"accuracy={best_row['accuracy']:.4f}"
    )

    best_model_name = str(best_row["model"])
    best_report_path = output_dir / \
        f"classification_report_{best_model_name}.txt"
    best_distribution_path = output_dir / \
        f"class_distribution_{best_model_name}.csv"

    if best_report_path.exists():
        # En iyi modelin detaylı raporunu terminale de basıyorum ki dosyayı açmadan hızlıca görebileyim.
        print("\nClassification report for best model:")
        print(best_report_path.read_text(encoding="utf-8"))

    if best_distribution_path.exists():
        # Model sınıfları dengesiz mi tahmin etmiş, onu da ekranda kontrol ediyorum.
        print("\nActual vs predicted class distribution for best model:")
        print(pd.read_csv(best_distribution_path).to_string(index=False))

    print(f"Results saved to: {results_path}")


if __name__ == "__main__":
    main()
