# 因檔案過大所以上傳到Youtube(影片連結：https://youtu.be/EX3wfRSM8HI )

# 1. 資料來源：本次使用資料來源於TriNetx
# 2. 研究目標：透過2個cohort 的資料來訓練LSTM這個AI模型後，在計算平均絕對誤差(Mean Absolute Error, MAE)和均方根誤差(Root Mean Square Error, RMSE)的準確度。
# 3. 分析：
    (1)匯入資料
    (2)載入套件
    (3)檢查資料缺失並進行填補
    (4)計算出兩個cohort的MAE和RMSE並與Naïve計算出的MAE和RMSE 
       來比較差異
    (5)繪製出訓練歷史圖以觀察訓練效果以及存活曲線圖
# 4.名詞解釋：
    (1) Naive（樸素基準模型，Naive Baseline / Persistence Model）在時間訓
        練模型中，是一個「完全不做複雜計算、只拿上一個時間點的數值當作下一個
        預測值」的極簡對照組，因此本次模型預測使用Naive計算出的MAE和RMSE來當
        作對照組。
# 5.Python的程式碼：(編寫過程有使用Chapgpt)
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error


LOOKBACK = 30 # 模型會看前30天的風險變化趨勢，來預測第31天的數值
TRAIN_FRACTION = 0.80
FORECAST_DAYS = 30  # 額外推算出未來 30 天的存活率走勢
EPOCHS = 150 #最大訓練週期
BATCH_SIZE = 32
RANDOM_SEED = 123

CSV_PATH = None

##固定隨機亂數種子(確保預測結果的再現性)
np.random.seed(RANDOM_SEED)
tf.keras.utils.set_random_seed(RANDOM_SEED)


def choose_csv_file():
    """Open a file dialog; fall back to asking for a path in the terminal."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askopenfilename(
            title="Select the TriNetX KM CSV file",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        root.destroy()
        if selected:
            return Path(selected)
    except Exception as exc:
        warnings.warn(f"Could not open file-selection window: {exc}")

    entered = input("Please enter the full path to the TriNetX CSV file: ").strip().strip('"')
    if not entered:
        raise FileNotFoundError("No CSV file was selected or entered.")
    return Path(entered)

##---------------讀取並整理資料---------------------------------
def load_km_data(csv_path: Path) -> pd.DataFrame:

 ###會檢查指定檔案是否存在，若是不存在停止執行程式
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

 ###從第一行讀取檔案
    df = pd.read_csv(csv_path, skiprows=0)

 ###設立欄位
    required_columns = [
        "Time (Days)",
        "Cohort 1: Survival Probability",
        "Cohort 1: Survival Probability 95 % CI Lower",
        "Cohort 1: Survival Probability 95 % CI Upper",
        "Cohort 2: Survival Probability",
        "Cohort 2: Survival Probability 95 % CI Lower",
        "Cohort 2: Survival Probability 95 % CI Upper",
    ]
 ###檢查前面的7個欄位是否存在於匯入的檔案中，如果少了，就停止程式並告訴你缺少哪些欄位。
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(
            "The CSV does not have the expected TriNetX KM columns. Missing: "
            + ", ".join(missing_columns)
        )
 ###從原本的檔案裡面，只留下前面指定的7個欄位，並建立出一個新的檔案
    df = df[required_columns].copy()

 ###掃描7個欄位將資料轉換成數值型態，如果無法轉換成數字，就改成NaN（缺失值），而不是直接讓程式報錯。
    for col in required_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

 ###刪掉Time(Days)欄位是NaN（缺失值）的資料
    df = df.dropna(subset=["Time (Days)"]).copy()

 ###將時間轉成整數
    df["Time (Days)"] = df["Time (Days)"].astype(int)

 ###將時間進行以小到大進行排序並刪除重複的日期
    df = df.sort_values("Time (Days)").drop_duplicates("Time (Days)").reset_index(drop=True)

 ###如果資料數量少於100筆，就停止程式
    if len(df) < 100:
        raise ValueError("There are too few time points for this example LSTM analysis.")

 ###檢查所有日期差異是否都等於 1
    day_differences = np.diff(df["Time (Days)"].to_numpy())
    if not np.all(day_differences == 1):
        raise ValueError(
            "Time (Days) is not a continuous daily sequence. Please inspect "
            "the missing or duplicated days before applying this LSTM script."
        )

 ###取出必要欄位中，除了時間欄位之外的所有欄位
    km_columns = required_columns[1:]

 ###檢查該欄位第一筆資料是否為 NaN
    for col in km_columns:
        if df[col].isna().iloc[0]:
            raise ValueError(f"The first value of '{col}' is missing; LOCF cannot fill it safely.")

 ###使用前一天已知的數值填補缺失值
        df[col] = df[col].ffill()

 ###再次檢查缺失值
        if df[col].isna().any():
            raise ValueError(f"'{col}' still contains missing values after forward filling.")

 ###限制存活率範圍
        df[col] = df[col].clip(lower=1e-8, upper=1.0)

    return df

##-------計算Cumulative Hazard與Delta Hazard-------------

 ###建立新函示，並建立副本
def add_hazard_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

 ###設定兩個 Cohort後，分別找到對應的Survival Probability欄位
    for cohort_id, cohort_name in [(0, "Cohort 1"), (1, "Cohort 2")]:
        survival_col = f"{cohort_name}: Survival Probability"
        survival = result[survival_col].to_numpy(dtype=float)

 ###檢查存活率是否上升
        if np.any(np.diff(survival) > 1e-7):
            warnings.warn(
                f"{cohort_name} survival curve has an upward step. "
                "KM survival curves are normally non-increasing; please inspect the source data."
            )
 ###計算累積風險函數(Cumulative Hazard)
        cumulative_hazard = -np.log(survival)

 ###計算每日風險增量(Hazard Increment)
        delta_hazard = np.diff(cumulative_hazard, prepend=cumulative_hazard[0])

 ###將負數歸零
        delta_hazard = np.maximum(delta_hazard, 0.0)

 ###將兩項計算結果新增欄位
        result[f"{cohort_name}: Cumulative Hazard"] = cumulative_hazard
        result[f"{cohort_name}: Delta Hazard"] = delta_hazard

 ###回傳加入新欄位的 DataFrame
    return result

##-------建立LSTM訓練資料-------------
def build_sequences(df: pd.DataFrame, lookback: int, cutoff_index: int):
    """Create supervised windows for a shared LSTM model across both cohorts."""
    cohort_specs = [
        (0, "Cohort 1", "Cohort 1: Delta Hazard", "Cohort 1: Survival Probability"),
        (1, "Cohort 2", "Cohort 2: Delta Hazard", "Cohort 2: Survival Probability"),
    ]

    training_deltas = []
    for _, _, delta_col, _ in cohort_specs:
        training_deltas.extend(df[delta_col].iloc[1:cutoff_index].to_list())

    delta_scale = float(np.max(training_deltas)) if training_deltas else 0.0 ####計算標準化尺度
    if not np.isfinite(delta_scale) or delta_scale <= 0:
        raise ValueError("Could not calculate a positive training scale for hazard increments.")

    train_samples = [] ####儲存訓練資料
    test_samples = [] ####儲存測試資料

    for cohort_id, cohort_name, delta_col, survival_col in cohort_specs:
        delta_hazard = df[delta_col].to_numpy(dtype=float)
        delta_scaled = delta_hazard / delta_scale
        survival = df[survival_col].to_numpy(dtype=float)
        days = df["Time (Days)"].to_numpy(dtype=int)

        for target_index in range(lookback, len(df)):
            past_delta = delta_scaled[target_index - lookback:target_index]
            cohort_feature = np.full(lookback, cohort_id, dtype=float)
            x_window = np.column_stack((past_delta, cohort_feature))
            target = float(delta_scaled[target_index])

            sample = {
                "day": int(days[target_index]),
                "cohort_id": cohort_id,
                "cohort": cohort_name,
                "x": x_window,
                "y_scaled": target,
                "actual_delta_hazard": float(delta_hazard[target_index]),
                "actual_survival": float(survival[target_index]),
                "previous_day_survival": float(survival[target_index - 1]),
            }

            if target_index < cutoff_index:
                train_samples.append(sample)
            else:
                test_samples.append(sample)

    train_samples.sort(key=lambda item: (item["day"], item["cohort_id"]))
    test_samples.sort(key=lambda item: (item["day"], item["cohort_id"]))

    if not train_samples or not test_samples:
        raise ValueError("No training or test sequences were generated. Check LOOKBACK and split settings.")

    x_train = np.stack([item["x"] for item in train_samples]).astype(np.float32)
    y_train = np.array([item["y_scaled" ] for item in train_samples], dtype=np.float32)
    x_test = np.stack([item["x"] for item in test_samples]).astype(np.float32)

    return x_train, y_train, x_test, train_samples, test_samples, delta_scale

##-----建立及訓練 LSTM --------------
def build_and_train_lstm(x_train: np.ndarray, y_train: np.ndarray):

  ###建立神經網路
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(x_train.shape[1], x_train.shape[2])),
            tf.keras.layers.LSTM(32),
            tf.keras.layers.Dense(8, activation="tanh"),
            tf.keras.layers.Dense(1),
        ]
    )
    
  ###設定模型學習率為0.0001，使用huber作為損失函數，訓練過程中額外顯示MAE。

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss="huber",
        metrics=["mae"],
    )

  ###驗證資料的Loss，如果連續50次訓練效果無改善，就停止程式
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=50,
        restore_best_weights=True,
    )

  ###開始訓練模型
    history = model.fit(
        x_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.10,
        shuffle=False,
        callbacks=[early_stopping],
        verbose=1,
    )

  ###回傳訓練模型
    return model, history

##------------計算預測結果及誤差--------------------

 ###還原標準化資料
def calculate_metrics(test_samples, predicted_delta_scaled, delta_scale):
    """Convert predicted hazard increments into survival and calculate errors."""
    predicted_delta_hazard = np.maximum(predicted_delta_scaled, 0.0) * delta_scale

 ###將Hazard increment轉換成Survival Probability後，儲存在新建立的空列表裡面
    rows = [] ####建立新的空列表
    for sample, pred_delta in zip(test_samples, predicted_delta_hazard):
        predicted_survival = sample["previous_day_survival"] * np.exp(-pred_delta)
        rows.append(
            {
                "Day": sample["day"],
                "Cohort": sample["cohort"],
                "Actual_Delta_Hazard": sample["actual_delta_hazard"],
                "Predicted_Delta_Hazard": pred_delta,
                "Actual_Survival": sample["actual_survival"],
                "Predicted_Survival_LSTM": predicted_survival,
                "Predicted_Survival_Naive": sample["previous_day_survival"],
            }
        )

    predictions = pd.DataFrame(rows)

##--------建立評估資料------------------

 ###將模型評估結果放入新建立的空列表
    metric_rows = []
    for cohort in ["Cohort 1", "Cohort 2", "Overall"]:
        subset = predictions if cohort == "Overall" else predictions[predictions["Cohort"] == cohort]

 ###取出真實的、LSTM預測以及naive預測的存活率
        actual = subset["Actual_Survival"].to_numpy()
        lstm_pred = subset["Predicted_Survival_LSTM"].to_numpy()
        naive_pred = subset["Predicted_Survival_Naive"].to_numpy()
 ###計算MAE及RMSE
        metric_rows.append(
            {
                "Cohort": cohort,
                "N_test_points": len(subset),
                "LSTM_MAE": mean_absolute_error(actual, lstm_pred),
                "LSTM_RMSE": np.sqrt(mean_squared_error(actual, lstm_pred)),
                "Naive_MAE": mean_absolute_error(actual, naive_pred),
                "Naive_RMSE": np.sqrt(mean_squared_error(actual, naive_pred)),
            }
        )

 ###回傳LSTM模型預測的結果
    return predictions, pd.DataFrame(metric_rows)

##--------預測未來30天的數據------------

def forecast_future(model, df, delta_scale, lookback, forecast_days):
    """Recursively forecast future survival curves for both cohorts."""

 ###建立空列表並找出前面使用真實資料測試的最後觀察日期(第1461天)
    future_rows = []
    last_day = int(df["Time (Days)"].iloc[-1])

 ###設定兩組Cohort
    cohort_specs = [
        (0, "Cohort 1", "Cohort 1: Delta Hazard", "Cohort 1: Survival Probability"),
        (1, "Cohort 2", "Cohort 2: Delta Hazard", "Cohort 2: Survival Probability"),
    ]

 ###逐一預測兩組資料並分別進行預測
    for cohort_id, cohort_name, delta_col, survival_col in cohort_specs:
        delta_history = (df[delta_col].to_numpy(dtype=float) / delta_scale).tolist()
        current_survival = float(df[survival_col].iloc[-1])

 ###建立未來預測迴圈後使用LSTM模型進行預測
        for step in range(1, forecast_days + 1):
            recent_delta = np.array(delta_history[-lookback:], dtype=np.float32)
            cohort_feature = np.full(lookback, cohort_id, dtype=np.float32)
            x_input = np.column_stack((recent_delta, cohort_feature))[None, :, :]

            pred_scaled = float(model.predict(x_input, verbose=0).reshape(-1)[0])
            pred_scaled = max(pred_scaled, 0.0)
            pred_delta_hazard = pred_scaled * delta_scale

            current_survival = current_survival * np.exp(-pred_delta_hazard)
            delta_history.append(pred_scaled)

            future_rows.append(
                {
                    "Day": last_day + step,
                    "Cohort": cohort_name,
                    "Predicted_Delta_Hazard": pred_delta_hazard,
                    "Predicted_Survival": current_survival,
                }
            )
 ###回傳結果
    return pd.DataFrame(future_rows)


def create_output_files(df, predictions, metrics, future, history, output_dir: Path):
    """Save CSV outputs and plots to the input file's folder."""
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics.to_csv(output_dir / "LSTM_test_metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(output_dir / "LSTM_test_predictions.csv", index=False, encoding="utf-8-sig")
    future.to_csv(output_dir / "LSTM_future_30_days.csv", index=False, encoding="utf-8-sig")

 ###建立KM的預測圖
    fig, ax = plt.subplots(figsize=(13, 7)) ####寬13英吋 長7英吋
    styles = [
        ("Cohort 1", "Cohort 1: Survival Probability",
         "Cohort 1: Survival Probability 95 % CI Lower",
         "Cohort 1: Survival Probability 95 % CI Upper"),
        ("Cohort 2", "Cohort 2: Survival Probability",
         "Cohort 2: Survival Probability 95 % CI Lower",
         "Cohort 2: Survival Probability 95 % CI Upper"),
    ]

    days = df["Time (Days)"].to_numpy()
    for cohort_name, survival_col, lower_col, upper_col in styles:
        ax.plot(days, df[survival_col], label=f"{cohort_name} observed KM", linewidth=1.8)
        ax.fill_between(
            days,
            df[lower_col].to_numpy(),
            df[upper_col].to_numpy(),
            alpha=0.12,
        )

 ###繪製LSTM的測試預測曲線
        test_subset = predictions[predictions["Cohort"] == cohort_name]
        ax.plot(
            test_subset["Day"],
            test_subset["Predicted_Survival_LSTM"],
            linestyle="--",
            linewidth=1.2,
            label=f"{cohort_name} LSTM test prediction",
        )

 ###繪製未來30天預測曲線
        future_subset = future[future["Cohort" ] == cohort_name]
        ax.plot(
            future_subset["Day"],
            future_subset["Predicted_Survival"],
            linestyle=":",
            linewidth=2.0,
            label=f"{cohort_name} LSTM future forecast",
        )


    cutoff_day = int(df["Time (Days)"].iloc[int(len(df) * TRAIN_FRACTION) - 1])
    ax.axvline(cutoff_day, linestyle="--", linewidth=1.0, label=f"Train/test split (day {cutoff_day})")
    ax.set_title("TriNetX KM Curves and Exploratory LSTM Forecast")
    ax.set_xlabel("Time (Days)")
    ax.set_ylabel("Survival Probability")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "LSTM_KM_forecast_plot.png", dpi=300)
    plt.close(fig)

 ###繪製模型訓練歷程
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history.history["loss"], label="Training loss")
    if "val_loss" in history.history:
        ax.plot(history.history["val_loss"], label="Validation loss")
    ax.set_title("LSTM Training History")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Huber Loss")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "LSTM_training_history.png", dpi=300)
    plt.close(fig)

##-------------建立主程式----------------------
def main():
    global model
    csv_path = Path(CSV_PATH) if CSV_PATH else choose_csv_file()
    print(f"\nReading file: {csv_path}")

    df = load_km_data(csv_path)
    df = add_hazard_columns(df)

    n_days = len(df)
    cutoff_index = int(np.floor(n_days * TRAIN_FRACTION))
    if cutoff_index <= LOOKBACK + 10:
        raise ValueError("Not enough training observations after applying LOOKBACK.")

    x_train, y_train, x_test, train_samples, test_samples, delta_scale = build_sequences(
        df, LOOKBACK, cutoff_index
    )

    ###顯示資料摘要
    print("\n========== Data summary ==========")
    print(f"Number of observed days: {n_days}")

    ###顯示總觀察天數
    print(f"Training period: day {int(df['Time (Days)'].iloc[0])} to {int(df['Time (Days)'].iloc[cutoff_index - 1])}")

    ###顯示訓練期間
    print(f"Testing period: day {int(df['Time (Days)'].iloc[cutoff_index])} to {int(df['Time (Days)'].iloc[-1])}")

    ###顯示測試期間、樣本數量
    print(f"Training sequences: {len(x_train)}")
    print(f"Testing sequences: {len(x_test)}")

    ###顯示 LSTM 輸入矩陣的形狀
    print(f"LSTM input shape: {x_train.shape}")

    ###顯示標準化尺度
    print(f"Hazard increment scale: {delta_scale:.8f}")

    ###建立模型後將測試資料輸入模型
    model, history = build_and_train_lstm(x_train, y_train)
    predicted_delta_scaled = model.predict(x_test, verbose=0).reshape(-1)

    ###計算MAE、RMSE、預測觀察期間結束後的 30 天存活率
    predictions, metrics = calculate_metrics(test_samples, predicted_delta_scaled, delta_scale)
    future = forecast_future(model, df, delta_scale, LOOKBACK, FORECAST_DAYS)

    ###設定輸出位置後輸出檔案
    output_dir = csv_path.parent
    create_output_files(df, predictions, metrics, future, history, output_dir)

    ###顯示測試結果
    print("\n========== Test metrics ==========")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.6f}"))

    ###顯示儲存檔案標題
    print("\n========== Files saved ==========")
    for filename in [
        "LSTM_test_metrics.csv",
        "LSTM_test_predictions.csv",
        "LSTM_future_30_days.csv",
        "LSTM_KM_forecast_plot.png",
        "LSTM_training_history.png",
    ]:
        print(output_dir / filename)

    print("\nAnalysis completed.")
    print(
        "Reminder: this is an exploratory prediction of aggregate KM curve changes, "
        "not an individual-level clinical risk prediction model."
    )


if __name__ == "__main__":
    main()



