import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    balanced_accuracy_score,
    average_precision_score,
    confusion_matrix,
)


# CONFIG

BASE_DIR = Path(r"C:\Users\sakha\Urban_project")
FILES = [
    BASE_DIR / "accidents_2018.csv",
    BASE_DIR / "accidents_2019.csv",
    BASE_DIR / "accidents_2020.csv",
    BASE_DIR / "accidents_2021.csv",
]

RANDOM_SEED = 42
TEST_SIZE = 0.30

TRAIN_YEARS = [2018, 2019, 2020]
TEST_YEAR = 2021

RUN_EDA = True  # can be turned off


# HELPERS


def _safe_col(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return df[name]
    return pd.Series([np.nan] * len(df), index=df.index)

def load_and_merge(files):
    dfs = []
    for f in files:
        df = pd.read_csv(f, sep=";", encoding="latin1")
        df["__source_file__"] = f.name
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)

def preprocess(acc: pd.DataFrame) -> pd.DataFrame:
    acc = acc.copy()
    print("Total rows after merging:", acc.shape)

    acc = acc[acc["UKATEGORIE"].isin([1, 2, 3])].copy()
    acc["severe"] = acc["UKATEGORIE"].isin([1, 2]).astype(int)

    drop_cols = ["UKATEGORIE", "OBJECTID", "LAND", "__source_file__", "STRASSE"]
    for c in drop_cols:
        if c in acc.columns:
            acc = acc.drop(columns=c)

    # Road surface merge
    road_raw = _safe_col(acc, "STRZUSTAND").combine_first(_safe_col(acc, "USTRZUSTAND"))
    road_num = pd.to_numeric(road_raw, errors="coerce")

    bad_road = road_raw.notna() & road_num.isna()
    print("Corrupted rows dropped (road condition not numeric):", int(bad_road.sum()))
    acc = acc.loc[~bad_road].copy()
    road_num = road_num.loc[~bad_road]

    acc["road_state"] = road_num  # {0,1,2}
    acc["wet_or_icy"] = road_num.isin([1, 2]).astype(int)

    # Other participant merge
    other_raw = _safe_col(acc, "IstSonstig").combine_first(_safe_col(acc, "IstSonstige"))
    other_num = pd.to_numeric(other_raw, errors="coerce")
    acc["IstSonstig_all"] = other_num.fillna(0).astype(int)

    # LOR merge
    acc["LOR_all"] = _safe_col(acc, "LOR").combine_first(_safe_col(acc, "LOR_ab_2021"))

    # Weekend + hour
    acc["weekend"] = acc["UWOCHENTAG"].isin([6, 7]).astype(int)

    acc["hour"] = pd.to_numeric(acc["USTUNDE"], errors="coerce")
    acc = acc.dropna(subset=["hour", "UWOCHENTAG", "UMONAT", "UJAHR"]).copy()
    acc["hour"] = acc["hour"].astype(int)

    # Involved flags
    involved_cols = ["IstRad", "IstPKW", "IstFuss", "IstKrad", "IstGkfz"]
    for c in involved_cols:
        if c in acc.columns:
            acc[c] = pd.to_numeric(acc[c], errors="coerce").fillna(0).astype(int)
        else:
            acc[c] = 0

    # Drop raw merged columns
    for c in ["STRZUSTAND", "USTRZUSTAND", "IstSonstig", "IstSonstige", "LOR", "LOR_ab_2021"]:
        if c in acc.columns:
            acc = acc.drop(columns=c)

    print("After preprocessing:", acc.shape)
    print("Share severe:", acc["severe"].mean().round(3))
    return acc


# EDA (plots)

def run_eda(acc: pd.DataFrame):
    # 1) Class distribution
    sev_counts = acc["severe"].value_counts().sort_index()
    plt.figure(figsize=(5, 4))
    plt.bar(["Non-severe (0)", "Severe (1)"], sev_counts.values)
    plt.title("Accident severity class distribution")
    plt.ylabel("Number of accidents")
    for i, v in enumerate(sev_counts.values):
        plt.text(i, v, f"{v}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.show()

    # Helper for severe share bars
    def severe_share_bar(df, group_col, title, label_map=None, order=None, figsize=(7,4)):
        tmp = df.copy()
        g = tmp[group_col]
        g = pd.to_numeric(g, errors="coerce")
        tmp["_grp_"] = g

        tab = (
            tmp.groupby("_grp_")["severe"]
            .agg(["mean", "size"])
            .rename(columns={"mean": "severe_share", "size": "n"})
            .reset_index()
        )

        if label_map is not None:
            tab["label"] = tab["_grp_"].map(label_map)
            tab = tab[tab["label"].notna()].copy()
        else:
            tab["label"] = tab["_grp_"].astype(str)

        if order is not None:
            tab["label"] = pd.Categorical(tab["label"], categories=order, ordered=True)
            tab = tab.sort_values("label")

        plt.figure(figsize=figsize)
        plt.bar(tab["label"].astype(str), tab["severe_share"])
        plt.ylabel("Share severe (fatal/serious)")
        plt.title(title)
        plt.xticks(rotation=25, ha="right")
        for i, (share, n) in enumerate(zip(tab["severe_share"], tab["n"])):
            plt.text(i, share, f"n={n}", ha="center", va="bottom", fontsize=9)
        plt.tight_layout()
        plt.show()

    # 2) Lighting (ULICHTVERH)
    licht_map = {0: "Daylight", 1: "Twilight", 2: "Darkness"}
    severe_share_bar(
        acc,
        "ULICHTVERH",
        "Severity by lighting condition (ULICHTVERH)",
        label_map=licht_map,
        order=["Daylight", "Twilight", "Darkness"],
    )

    # 3) Road surface (0/1/2)
    road_map = {0: "Dry", 1: "Wet", 2: "Snow/Ice"}
    severe_share_bar(
        acc.dropna(subset=["road_state"]),
        "road_state",
        "Severity by road surface condition",
        label_map=road_map,
        order=["Dry", "Wet", "Snow/Ice"],
    )

    # 4) Involved road user (conditional on involvement)
    involved_cols = ["IstFuss", "IstRad", "IstKrad", "IstPKW", "IstGkfz"]
    user_label = {
        "IstFuss": "Pedestrian",
        "IstRad": "Bicycle",
        "IstKrad": "Motorcycle",
        "IstPKW": "Car",
        "IstGkfz": "Goods vehicle",
    }
    rows = []
    for col in involved_cols:
        sub = acc[acc[col] == 1]
        if len(sub) > 0:
            rows.append({"type": user_label.get(col, col), "severe_share": sub["severe"].mean(), "n": len(sub)})
    sev_by_user = pd.DataFrame(rows).sort_values("severe_share", ascending=False)

    plt.figure(figsize=(7, 4))
    plt.bar(sev_by_user["type"], sev_by_user["severe_share"])
    plt.ylabel("Share severe (fatal/serious)")
    plt.title("Severity by involved road user (conditional on involvement)")
    plt.xticks(rotation=25, ha="right")
    for i, (share, n) in enumerate(zip(sev_by_user["severe_share"], sev_by_user["n"])):
        plt.text(i, share, f"n={n}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.show()

    # 5) UART (top 8 by frequency)
    if "UART" in acc.columns:
        top_uart = acc["UART"].value_counts().head(8).index
        tmp = acc[acc["UART"].isin(top_uart)].copy()
        tmp["UART"] = pd.to_numeric(tmp["UART"], errors="coerce")
        tab = tmp.groupby("UART")["severe"].agg(["mean", "size"]).rename(columns={"mean": "severe_share", "size": "n"})
        tab = tab.loc[top_uart]

        plt.figure(figsize=(7, 4))
        plt.bar(tab.index.astype(str), tab["severe_share"].values)
        plt.ylabel("Share severe (fatal/serious)")
        plt.title("Severity by accident type (UART) — top 8 most frequent")
        for i, (share, n) in enumerate(zip(tab["severe_share"].values, tab["n"].values)):
            plt.text(i, share, f"n={n}", ha="center", va="bottom", fontsize=9)
        plt.tight_layout()
        plt.show()


# MODELING

def make_X_y(acc: pd.DataFrame, include_lor_all: bool, include_year: bool):
    categorical = ["UMONAT", "UWOCHENTAG", "BEZ", "ULICHTVERH", "UART", "UTYP1"]
    if include_year:
        categorical = ["UJAHR"] + categorical
    if include_lor_all:
        categorical = categorical[:3] + ["LOR_all"] + categorical[3:]

    involved_cols = ["IstRad", "IstPKW", "IstFuss", "IstKrad", "IstGkfz"]
    binary = ["wet_or_icy", "weekend"] + involved_cols + ["IstSonstig_all"]
    numeric = ["hour"]

    for c in categorical + binary + numeric:
        if c not in acc.columns:
            acc[c] = np.nan

    X = acc[categorical + binary + numeric].copy()
    y = acc["severe"].astype(int)

    # categorical -> string with "missing"
    for col in categorical:
        X[col] = pd.to_numeric(X[col], errors="coerce")
        X[col] = X[col].where(pd.notna(X[col]), "missing").astype(str)

    # numeric/binary -> numeric
    for col in binary + numeric:
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0)

    return X, y, categorical, binary, numeric

def build_pipeline(categorical, binary, numeric):
    preprocess = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), categorical),
            ("rest", "passthrough", numeric + binary),
        ],
        remainder="drop",
    )
    clf = LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        solver="saga",
        n_jobs=-1,
    )
    return Pipeline([("prep", preprocess), ("clf", clf)])

def _extract_darkness_or(pipe, categorical, binary, numeric):
    ohe: OneHotEncoder = pipe.named_steps["prep"].named_transformers_["cat"]
    cat_names = ohe.get_feature_names_out(categorical)
    rest_names = np.array(numeric + binary, dtype=object)
    feature_names = np.concatenate([cat_names, rest_names])

    coefs = pipe.named_steps["clf"].coef_[0]
    odds = np.exp(coefs)

    # match ULICHTVERH category 2 (darkness)
    for i, fn in enumerate(feature_names):
        if fn.startswith("ULICHTVERH_") and (fn.endswith("_2") or fn.endswith("_2.0")):
            return float(odds[i])
    return np.nan

def evaluate_run(name, pipe, X_train, y_train, X_test, y_test, categorical, binary, numeric):
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    acc = (tp + tn) / (tp + tn + fp + fn)
    bal = balanced_accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    ap = average_precision_score(y_test, y_proba)

    sev_prec = tp / (tp + fp) if (tp + fp) else np.nan
    sev_rec = tp / (tp + fn) if (tp + fn) else np.nan

    darkness_or = _extract_darkness_or(pipe, categorical, binary, numeric)

    return {
        "Model": name,
        "Accuracy": acc,
        "BalancedAcc": bal,
        "ROC_AUC": auc,
        "AP": ap,
        "Sev_Prec": sev_prec,
        "Sev_Recall": sev_rec,
        "Darkness_OR": darkness_or,
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }


# MAIN

def main():
    acc_raw = load_and_merge(FILES)
    acc = preprocess(acc_raw)

    if RUN_EDA:
        run_eda(acc)

    # Fixed random split indices (for fair comparison)
    idx = acc.index.to_numpy()
    y_all = acc["severe"].astype(int).to_numpy()
    train_idx, test_idx = train_test_split(
        idx, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y_all
    )

    # 1) Random split WITH LOR_all (include year)
    X1, y1, cat1, bin1, num1 = make_X_y(acc.copy(), include_lor_all=True, include_year=True)
    pipe1 = build_pipeline(cat1, bin1, num1)
    res1 = evaluate_run(
        "Random split (WITH LOR_all)",
        pipe1,
        X1.loc[train_idx], y1.loc[train_idx],
        X1.loc[test_idx], y1.loc[test_idx],
        cat1, bin1, num1
    )

    # 2) Random split NO LOR_all (include year)
    X2, y2, cat2, bin2, num2 = make_X_y(acc.copy(), include_lor_all=False, include_year=True)
    pipe2 = build_pipeline(cat2, bin2, num2)
    res2 = evaluate_run(
        "Random split (NO LOR_all)",
        pipe2,
        X2.loc[train_idx], y2.loc[train_idx],
        X2.loc[test_idx], y2.loc[test_idx],
        cat2, bin2, num2
    )

    # 3) Time-based split (train 2018–2020, test 2021) with UJAHR REMOVED
    year_num = pd.to_numeric(acc["UJAHR"], errors="coerce")
    tr_mask = year_num.isin(TRAIN_YEARS)
    te_mask = year_num.eq(TEST_YEAR)

    X3, y3, cat3, bin3, num3 = make_X_y(acc.copy(), include_lor_all=False, include_year=False)  # <-- no UJAHR
    pipe3 = build_pipeline(cat3, bin3, num3)
    res3 = evaluate_run(
        "Time split 2018–2020 → 2021 (NO UJAHR)",
        pipe3,
        X3.loc[tr_mask], y3.loc[tr_mask],
        X3.loc[te_mask], y3.loc[te_mask],
        cat3, bin3, num3
    )

    results = pd.DataFrame([res1, res2, res3])

    table = results[[
        "Model",
        "Accuracy", "BalancedAcc", "ROC_AUC", "AP",
        "Sev_Prec", "Sev_Recall", "Darkness_OR",
    ]].copy()

    for c in ["Accuracy", "BalancedAcc", "ROC_AUC", "AP", "Sev_Prec", "Sev_Recall", "Darkness_OR"]:
        table[c] = table[c].astype(float).round(3)

    print("\n==================== COMPARISON TABLE ====================")
    print(table.to_string(index=False))

    print("\n(Extra) Confusion matrix counts:")
    print(results[["Model", "TN", "FP", "FN", "TP"]].to_string(index=False))

if __name__ == "__main__":
    main()
