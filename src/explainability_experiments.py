from __future__ import annotations
from sklearn.metrics import f1_score
from sklearn.linear_model import Ridge
from sklearn.inspection import permutation_importance
from sklearn.ensemble import HistGradientBoostingClassifier
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

# İşlemciyi fazla zorlamasın diye paralel thread sayısını sakin tutuyorum.

CLASS_NAME_MAP = {  #Sayısal sınıfları isimlere çeviriyor.
    0: "Good",
    1: "Moderate",
    2: "Unhealthy for Sensitive Groups",
    3: "Unhealthy",
    4: "Very Unhealthy",
    5: "Hazardous",
}
LEAKAGE_COLUMNS = ["PM2.5", "air_quality_class", "air_quality_label"]
TIME_COLUMNS = ["year", "month", "day", "hour"]


def parse_args() -> argparse.Namespace:
    # Açıklanabilirlik çıktılarında kaç örnek kullanacağımı terminalden ayarlayabiliyorum.
    parser = argparse.ArgumentParser(
        description="Create dependency-free LIME-style explanations for the PM2.5 classifier."
    )
    parser.add_argument(
        "--input", default="data/processed/air_quality_with_classes.csv")
    parser.add_argument("--output-dir", default="results/explainability")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--train-sample-size", type=int, default=120000)
    parser.add_argument("--importance-sample-size", type=int, default=5000)
    parser.add_argument("--explain-samples", type=int, default=6)
    parser.add_argument("--perturbations", type=int, default=2500)
    parser.add_argument("--enable-shap", action="store_true")
    parser.add_argument("--shap-background-size", type=int, default=100)
    parser.add_argument("--shap-sample-size", type=int, default=200)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def sort_chronologically(df: pd.DataFrame) -> pd.DataFrame:
    # Veriyi yine zaman sırasına alıyorum
    sort_cols = [col for col in TIME_COLUMNS if col in df.columns]
    if sort_cols:
        return df.sort_values(sort_cols).reset_index(drop=True)
    return df.reset_index(drop=True)


def prepare_classification_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    # Sınıflandırma için hedefi ayırıp modele verilmemesi gereken kolonları temizliyorum.
    if "air_quality_label" not in df.columns:
        raise ValueError("Missing target column: air_quality_label")

    df = sort_chronologically(df)
    y = df["air_quality_label"].astype(int).copy()
    drop_cols = [col for col in LEAKAGE_COLUMNS if col in df.columns]
    # PM2.5 ve ondan üretilen sınıf kolonlarını çıkarıyorum; açıklama da temiz veri üstünden olsun.
    X = df.drop(columns=drop_cols)

    bool_cols = X.select_dtypes(include=["bool"]).columns.tolist()
    if bool_cols:
        # Boolean kolonları sayıya çeviriyorum ki model tarafında tip karmaşası olmasın.
        X[bool_cols] = X[bool_cols].astype(int)

    non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        # Bu dosyada model direkt sayısal veri bekliyor; kategorik kolon kalırsa burada yakalıyorum.
        raise ValueError(
            f"Non-numeric columns found after preprocessing: {non_numeric}")

    return X, y


def chronological_split(
    X: pd.DataFrame, y: pd.Series, test_size: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    # Test kısmını verinin sonundan ayırıyorum; geçmişle eğitip geleceği denemiş gibi oluyoruz.
    split_idx = int(len(X) * (1.0 - test_size))
    return X.iloc[:split_idx], X.iloc[split_idx:], y.iloc[:split_idx], y.iloc[split_idx:]


def sample_rows(
    X: pd.DataFrame, y: pd.Series, sample_size: int
) -> tuple[pd.DataFrame, pd.Series]:
    # Çok büyük veride açıklama almak ağırlaştığı için zaman boyunca eşit aralıklı örnekler seçiyor
    if not sample_size or len(X) <= sample_size:
        return X, y
    idx = np.linspace(0, len(X) - 1, sample_size, dtype=int)
    return X.iloc[idx].copy(), y.iloc[idx].copy()


def local_lime_explanation(
    model: HistGradientBoostingClassifier,
    X_train: pd.DataFrame,
    instance: pd.Series,
    predicted_class: int,
    perturbations: int,
    random_state: int,
) -> pd.DataFrame:
    # Tek bir tahmin için hangi feature’lar bu kararı artırdı veya azalttı?
    rng = np.random.default_rng(random_state)
    feature_names = X_train.columns.to_numpy()
    train_values = X_train.to_numpy(dtype=float)
    x0 = instance.to_numpy(dtype=float)  #Feature isimleri, train değerleri ve açıklanacak örnek numpy formatına çevriliyor.

    means = np.nanmean(train_values, axis=0)
    stds = np.nanstd(train_values, axis=0)
    # Standart sapması sıfır olan kolon olursa bölme hatası çıkmasın diye 1'e çekiyorum.
    stds = np.where(stds <= 1e-9, 1.0, stds)

    binary_mask = np.array(
        [set(pd.unique(X_train[col].dropna())).issubset(
            {0, 1}) for col in X_train.columns]
    )

    # Açıklanacak örneğin etrafında rastgele sentetik örnekler oluşturuluyor
    noise = rng.normal(loc=0.0, scale=0.75, size=(
        perturbations, len(feature_names)))
    synthetic = x0 + noise * stds

    if binary_mask.any():
        # 0/1 kolonları normal dağılımla bozulmak yerine yine 0/1 kalacak şekilde üretiyorum.
        binary_rates = np.clip(np.nanmean(
            train_values[:, binary_mask], axis=0), 0.01, 0.99)
        synthetic[:, binary_mask] = rng.binomial(
            1, binary_rates, size=(perturbations, int(binary_mask.sum()))
        )

    synthetic[0, :] = x0
    # İlk sentetik satır orijinal örnek yapılıyor.
    synthetic_df = pd.DataFrame(synthetic, columns=X_train.columns)

    proba = model.predict_proba(synthetic_df)
    class_index = list(model.classes_).index(predicted_class)
    # Model bu sentetik örnekler için sınıf olasılıkları üretiyor.
    target_proba = proba[:, class_index]

    scaled_distance = np.sqrt(np.sum(((synthetic - x0) / stds) ** 2, axis=1))
    kernel_width = np.sqrt(len(feature_names)) * 0.75 #Sentetik örneklerin orijinal örneğe uzaklığı hesaplanıyor.
    
    weights = np.exp(-((scaled_distance**2) / (kernel_width**2)))  ## Asıl örneğe yakın sahte satırlara daha çok ağırlık veriyorum.

    local_X = (synthetic - means) / stds
    surrogate = Ridge(alpha=1.0, random_state=random_state)
    
    surrogate.fit(local_X, target_proba, sample_weight=weights) #Lokal bölgede Ridge surrogate model eğitiliyor.

    coefs = surrogate.coef_
    # Katsayı ile örneğin değeri birleşince bu gözlemde hangi özellik ne kadar itmiş onu buluyorum.
    contributions = coefs * ((x0 - means) / stds)
    explanation = pd.DataFrame(   #En etkili feature’lar üstte olacak şekilde tabloya koyuyorum.
        {
            "feature": feature_names,
            "instance_value": x0,
            "local_coefficient": coefs,
            "local_contribution": contributions,
            "abs_contribution": np.abs(contributions),
        }
    ).sort_values("abs_contribution", ascending=False)

    return explanation


def save_bar_plot(
    df: pd.DataFrame,
    value_col: str,
    label_col: str,
    title: str,
    output_path: Path,
    top_n: int = 15,
) -> None:
    # feature importance grafiği kaydediyor.
    top = df.head(top_n).iloc[::-1]
    plt.figure(figsize=(9, 6))
    colors = ["#31688e" if value >=
              0 else "#b44d4d" for value in top[value_col]]
    plt.barh(top[label_col], top[value_col], color=colors)
    plt.title(title)
    plt.xlabel(value_col.replace("_", " ").title())
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def maybe_run_shap_explanations(
    model: HistGradientBoostingClassifier,
    X_fit: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path,
    background_size: int,
    sample_size: int,
    random_state: int,
) -> str:
    # SHAP opsiyonel; kuruluysa çalıştırıyorum, kurulu değilse akışı bozmadan not düşüyorum.
    try:
        import shap
    except ImportError:
        message = "SHAP skipped because the 'shap' package is not installed."
        (output_dir / "shap_status.txt").write_text(message, encoding="utf-8")
        return "SHAP skipped: package not installed"

    background, _ = sample_rows(
        X_fit,
        pd.Series(np.zeros(len(X_fit), dtype=int), index=X_fit.index),
        background_size,
    )
    # SHAP için küçük bir arka plan örneği seçiyorum
    X_shap, y_shap = sample_rows(X_test, y_test, sample_size)

    # Modelin predict_proba çıktısını açıklıyoruz, yani sınıf olasılıklarına bakıyorum.
    explainer = shap.Explainer(
        model.predict_proba,
        shap.maskers.Independent(background),
        algorithm="permutation",
    )
    shap_values = explainer(
        X_shap,
        max_evals=max(2 * X_shap.shape[1] + 1, 500),
        silent=True,
    )

    values = np.asarray(shap_values.values)
    if values.ndim == 2:
        
        mean_abs = np.abs(values).mean(axis=0)
        class_names = ["model_output"]
    else:
        
        mean_abs = np.abs(values).mean(axis=(0, 2))
        class_names = [CLASS_NAME_MAP[int(label)] for label in model.classes_]

    global_importance = pd.DataFrame(
        {
            "feature": X_shap.columns,
            "mean_abs_shap": mean_abs,
        }
    ).sort_values("mean_abs_shap", ascending=False)
    global_importance.to_csv(
        output_dir / "shap_global_importance.csv", index=False)
    save_bar_plot(
        global_importance,
        value_col="mean_abs_shap",
        label_col="feature",
        title="Global SHAP importance for PM2.5 class prediction",
        output_path=output_dir / "shap_global_importance.png",
    )

    if values.ndim == 3:
        # Sınıf sınıf bakmak istersek diye SHAP önemlerini ayrıca tabloya yazıyorum.
        per_class_rows = []
        for class_index, class_name in enumerate(class_names):
            class_importance = np.abs(values[:, :, class_index]).mean(axis=0)
            for feature, importance in zip(X_shap.columns, class_importance):
                per_class_rows.append(
                    {
                        "class": class_name,
                        "feature": feature,
                        "mean_abs_shap": importance,
                    }
                )
        pd.DataFrame(per_class_rows).sort_values(
            ["class", "mean_abs_shap"], ascending=[True, False]
        ).to_csv(output_dir / "shap_class_importance.csv", index=False)

    local_rows = []
    max_local = min(6, len(X_shap))
    predictions = model.predict(X_shap.iloc[:max_local])
    for local_id in range(max_local):
        # İlk birkaç test örneği için tekil SHAP grafikleri de çıkarıyorum.
        predicted_class = int(predictions[local_id])
        class_index = list(model.classes_).index(predicted_class)
        if values.ndim == 3:
            local_values = values[local_id, :, class_index]
        else:
            local_values = values[local_id, :]

        local_df = pd.DataFrame(
            {
                "explanation_id": local_id + 1,
                "true_class": int(y_shap.iloc[local_id]),
                "true_class_name": CLASS_NAME_MAP[int(y_shap.iloc[local_id])],
                "predicted_class": predicted_class,
                "predicted_class_name": CLASS_NAME_MAP[predicted_class],
                "feature": X_shap.columns,
                "feature_value": X_shap.iloc[local_id].to_numpy(),
                "shap_value": local_values,
                "abs_shap_value": np.abs(local_values),
            }
        ).sort_values("abs_shap_value", ascending=False)
        local_rows.append(local_df)
        save_bar_plot(
            local_df,
            value_col="shap_value",
            label_col="feature",
            title=f"SHAP local explanation {local_id + 1}: {CLASS_NAME_MAP[predicted_class]}",
            output_path=output_dir /
            f"shap_local_explanation_{local_id + 1}.png",
            top_n=12,
        )

    pd.concat(local_rows, ignore_index=True).to_csv(
        output_dir / "shap_local_explanations.csv", index=False
    )
    message = (
        f"SHAP completed with {len(background)} background rows and "
        f"{len(X_shap)} explained test rows."
    )
    (output_dir / "shap_status.txt").write_text(message, encoding="utf-8")
    return message


def main() -> None:
    # Açıklanabilirlik akışı burada: modeli eğit, global önemleri çıkar, sonra tekil örnekleri açıkla.
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    X, y = prepare_classification_data(pd.read_csv(args.input))
    X_train, X_test, y_train, y_test = chronological_split(
        X, y, args.test_size)
    X_fit, y_fit = sample_rows(X_train, y_train, args.train_sample_size)

    # Açıklayacağım modeli burada tekrar eğitiyorum; ana classification dosyasındaki en iyi modele yakın bir kurulum.
    model = HistGradientBoostingClassifier(random_state=args.random_state)
    start = time.perf_counter()
    model.fit(X_fit, y_fit)
    training_time = time.perf_counter() - start

    y_pred = model.predict(X_test)
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    # Global önem tarafında "bu kolonu bozarsam skor ne kadar düşüyor?" mantığıyla bakıyorum.
    X_importance, y_importance = sample_rows(
        X_test, y_test, args.importance_sample_size
    )
    importance = permutation_importance(
        model,
        X_importance,
        y_importance,
        n_repeats=5,
        random_state=args.random_state,
        scoring="f1_macro",
        n_jobs=1,
    )
    importance_df = pd.DataFrame(
        {
            "feature": X.columns,
            "importance_mean": importance.importances_mean,
            "importance_std": importance.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    importance_df.to_csv(
        output_dir / "classification_permutation_importance.csv", index=False)
    save_bar_plot(
        importance_df,
        value_col="importance_mean",
        label_col="feature",
        title="Global permutation importance for PM2.5 class prediction",
        output_path=output_dir / "classification_permutation_importance.png",
    )

    local_rows: list[pd.DataFrame] = []
    selected_indices: list[int] = []
    for class_id in sorted(CLASS_NAME_MAP):
        # Mümkünse her sınıftan bir örnek seçiyorum ki açıklamalar tek sınıfa sıkışmasın.
        class_positions = np.flatnonzero(y_test.to_numpy() == class_id)
        if len(class_positions) == 0:
            continue
        selected_indices.append(int(class_positions[0]))
        if len(selected_indices) >= args.explain_samples:
            break

    for explanation_id, position in enumerate(selected_indices, start=1):
        # Seçtiğim test satırını tek tek açıklıyorum; raporda örnek vaka gibi kullanılabilir.
        instance = X_test.iloc[position]
        true_class = int(y_test.iloc[position])
        predicted_class = int(model.predict(instance.to_frame().T)[0])
        predicted_proba = float(
            model.predict_proba(instance.to_frame().T)[0][
                list(model.classes_).index(predicted_class)
            ]
        )

        explanation = local_lime_explanation(
            model=model,
            X_train=X_fit,
            instance=instance,
            predicted_class=predicted_class,
            perturbations=args.perturbations,
            random_state=args.random_state + explanation_id,
        )
        explanation.insert(0, "explanation_id", explanation_id)
        explanation.insert(1, "test_position", position)
        explanation.insert(2, "true_class", true_class)
        explanation.insert(3, "true_class_name", CLASS_NAME_MAP[true_class])
        explanation.insert(4, "predicted_class", predicted_class)
        explanation.insert(5, "predicted_class_name",
                           CLASS_NAME_MAP[predicted_class])
        explanation.insert(6, "predicted_probability", predicted_proba)
        local_rows.append(explanation)

        save_bar_plot(
            explanation,
            value_col="local_contribution",
            label_col="feature",
            title=(
                f"LIME-style local explanation {explanation_id}: "
                f"{CLASS_NAME_MAP[predicted_class]}"
            ),
            output_path=output_dir / f"local_explanation_{explanation_id}.png",
            top_n=12,
        )

    local_df = pd.concat(local_rows, ignore_index=True)
    local_df.to_csv(
        output_dir / "lime_style_local_explanations.csv", index=False)

    shap_status = "SHAP not requested"
    if args.enable_shap:
        # Kullanıcı isterse daha detaylı SHAP çıktısını da aynı klasöre ekliyorum.
        shap_status = maybe_run_shap_explanations(
            model=model,
            X_fit=X_fit,
            X_test=X_test,
            y_test=y_test,
            output_dir=output_dir,
            background_size=args.shap_background_size,
            sample_size=args.shap_sample_size,
            random_state=args.random_state,
        )

    summary = pd.DataFrame(
        [
            {
                "model": "HistGradientBoostingClassifier",
                "train_rows_used": len(X_fit),
                "test_rows": len(X_test),
                "training_time_sec": training_time,
                "test_macro_f1": macro_f1,
                "method": "Permutation importance + dependency-free LIME-style local surrogate + optional SHAP",
                "shap_status": shap_status,
            }
        ]
    )
    summary.to_csv(output_dir / "explainability_summary.csv", index=False)

    print(f"Explainability outputs saved to: {output_dir.resolve()}")
    print(f"Test macro F1 of explained model: {macro_f1:.4f}")


if __name__ == "__main__":
    main()
