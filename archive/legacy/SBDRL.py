import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Flatten, Dropout
from collections import deque
import random


f = "https://raw.githubusercontent.com/BongweKE/Hist_Data_SPX/main/SPX/1m_data/DAT_MT_SPXUSD_M1_2023.csv"
cols = ["Date", "Time", "Open", "High", "Low", "Close", "Volume"]
df = pd.read_csv(f, names=cols, header=None)

df = df.assign(DTime=pd.to_datetime(df.Date.astype(str) + " - " + df.Time.astype(str)))
df.set_index("DTime", inplace=True)
df.index = df.index.tz_localize("UTC").tz_convert("America/New_York")
df["dayofweek"] = df.index.dayofweek
# Filter out weekend data
df_weekdays = df[df.index.dayofweek < 5]  # 0: Monday - 4: Friday
# Remove Unused Col
del df["Volume"]


# Create Session labels (using the assign_session function)
def assign_session(row):
    hour = row.name.hour
    if 19 <= hour <= 23 or 0 <= hour <= 4:
        return "Asian"
    elif 3 <= hour <= 12:
        return "London"
    elif 8 <= hour <= 17:
        return "New York"
    else:
        return "Other"


df["Session"] = df.apply(assign_session, axis=1)


def calculate_shifted_values(df, column, t, shifts=[1, 2, 3]):
    """Calculates shifted values for a given column.

    Creates a sort of lagged effect for the given column.

    Args:
      df: The DataFrame containing the data.
      column: The column to calculate shifted values for.
      shifts: A list of shifts to apply.
      t: The time period for which to calculate shifted values.

    Returns:
      A DataFrame with shifted values.
    """

    if t not in ["D", "W"]:
        raise ValueError("t must be 'D' or 'W'.")

    if column == "High":
        resampled = df[column].resample(t).max()
    elif column == "Low":
        resampled = df[column].resample(t).min()
    else:
        raise ValueError("column must be 'High' or 'Low'.")

    if t == "D":
        prefix = "d"
    elif t == "W":
        prefix = "w"

    shifted_values = {
        f"{prefix}_n-{shift}_{column}": resampled.shift(shift) for shift in shifts
    }
    return pd.DataFrame(shifted_values)


df_weekly_highs_lows = pd.concat(
    [
        calculate_shifted_values(df=df, column="High", t="W"),
        calculate_shifted_values(df=df, column="Low", t="W"),
    ],
    axis=1,
).fillna(method="bfill")


df_daily_highs_lows = pd.concat(
    [
        calculate_shifted_values(df=df, column="High", t="D"),
        calculate_shifted_values(df=df, column="Low", t="D"),
    ],
    axis=1,
).fillna(method="bfill")


df["Date"] = pd.to_datetime(df["Date"])
df["Date"] = df["Date"].dt.tz_localize("America/New_York")

start_date = pd.to_datetime("2023-11-01").tz_localize(
    "America/New_York"
)  # Adjust as needed
end_date = pd.to_datetime("2023-12-01").tz_localize(
    "America/New_York"
)  # Adjust as needed
df_subset = df[(df.index >= start_date) & (df.index <= end_date)]


# Merge DataFrames
df_merged = pd.merge_asof(
    df[df.index >= df_weekly_highs_lows.index[0]],
    df_weekly_highs_lows,
    left_on="Date",
    right_index=True,
    direction="backward",
)


df_merged_2 = pd.merge_asof(
    df_merged,
    df_daily_highs_lows[df_daily_highs_lows.index >= df_merged.index[0]],
    left_on="Date",
    right_index=True,
    direction="backward",
).dropna()


df_15min = df_merged_2.resample("15T").agg(
    {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "w_n-1_High": "mean",
        "w_n-2_High": "mean",
        "w_n-3_High": "mean",
        "w_n-1_Low": "mean",
        "w_n-2_Low": "mean",
        "w_n-3_Low": "mean",
        "d_n-1_High": "mean",
        "d_n-2_High": "mean",
        "d_n-3_High": "mean",
        "d_n-1_Low": "mean",
        "d_n-2_Low": "mean",
        "d_n-3_Low": "mean",
    }
)


def detect_fvg(df):
    """Detects Fair Value Gaps (FVGs) in a DataFrame.

    Args:
      df: A pandas DataFrame with columns 'Open', 'High', 'Low', 'Close', and a DatetimeIndex.

    Returns:
      A pandas DataFrame with FVG information.
    """

    fvg_list = []
    for i in range(2, len(df)):
        # Extract datetime index
        current_index = df.index[i]
        previous_index = df.index[i - 1]
        two_candles_ago_index = df.index[i - 2]

        # Bullish FVG
        if df["High"][two_candles_ago_index] < df["Low"][current_index]:
            fvg_list.append(
                {
                    "fvg_start": df.loc[two_candles_ago_index]["High"],
                    "fvg_end": df.loc[current_index]["Low"],
                    "fvg_type": 1,
                    "fvg_third_candle_index": current_index,
                }
            )
        # Bearish FVG
        elif df["Low"][two_candles_ago_index] > df["High"][current_index]:
            fvg_list.append(
                {
                    "fvg_start": df.loc[two_candles_ago_index]["Low"],
                    "fvg_end": df.loc[current_index]["High"],
                    "fvg_type": -1,
                    "fvg_third_candle_index": current_index,
                }
            )

    fvg_df = pd.DataFrame(fvg_list).set_index("fvg_third_candle_index")
    return fvg_df


fvg_df = detect_fvg(df_15min)


def get_min_above_high(row):
    relevant_values = row[
        [
            "w_n-1_High",
            "w_n-2_High",
            "w_n-3_High",
            "w_n-1_Low",
            "w_n-2_Low",
            "w_n-3_Low",
            "d_n-1_High",
            "d_n-2_High",
            "d_n-3_High",
            "d_n-1_Low",
            "d_n-2_Low",
            "d_n-3_Low",
        ]
    ][row > row["High"]]
    if not relevant_values.empty:
        return relevant_values.min()
    else:
        return None


def get_max_below_low(row):
    relevant_values = row[
        [
            "w_n-1_High",
            "w_n-2_High",
            "w_n-3_High",
            "w_n-1_Low",
            "w_n-2_Low",
            "w_n-3_Low",
            "d_n-1_High",
            "d_n-2_High",
            "d_n-3_High",
            "d_n-1_Low",
            "d_n-2_Low",
            "d_n-3_Low",
        ]
    ][row < row["Low"]]
    if not relevant_values.empty:
        return relevant_values.max()
    else:
        return None


df_15min["bullish_target"] = df_15min.apply(get_min_above_high, axis=1)
df_15min["bearish_target"] = df_15min.apply(get_max_below_low, axis=1)


def calculate_stop_price(df, fvg_df):
    """Calculates the stop price for each FVG based on the previous candle.

    Args:
      df: The original DataFrame with price data.
      fvg_df: A DataFrame containing FVG information with a datetime index.

    Returns:
      A DataFrame with the 'stop_price' added.

    """
    # Initialize stop_price column
    fvg_df["stop_price"] = np.nan

    # Create a shifted DataFrame to get previous candle data
    df_shifted = df.shift(1)

    # Aligning index of fvg_df with the shifted dataframe
    fvg_df["original_index"] = fvg_df.index
    fvg_df = fvg_df.merge(
        df_shifted[["Low", "High"]], left_index=True, right_index=True, how="left"
    )

    # Assign stop prices based on FVG type
    fvg_df.loc[fvg_df["fvg_type"] == 1, "stop_price"] = fvg_df.loc[
        fvg_df["fvg_type"] == 1, "Low"
    ]
    fvg_df.loc[fvg_df["fvg_type"] == -1, "stop_price"] = fvg_df.loc[
        fvg_df["fvg_type"] == -1, "High"
    ]

    # Reset index to original_index
    fvg_df.set_index("original_index", inplace=True)

    return fvg_df


def calculate_fvg_features(fvg_df, df):
    """Calculates FVG features.

    Args:
      fvg_df: A DataFrame containing FVG information (fvg_start, fvg_end, fvg_type).
      df: The original DataFrame with price data (Low, High).

    Returns:
      A DataFrame with FVG features (t_0, t_1, outcome, duration).
    """

    # Calculate FVG size and category
    fvg_df["fvg_size"] = abs(fvg_df["fvg_end"] - fvg_df["fvg_start"])
    fvg_size_quartiles = fvg_df["fvg_size"].quantile([0.25, 0.5, 0.75])
    fvg_df["fvg_size_category"] = pd.cut(
        fvg_df["fvg_size"],
        bins=[-np.inf, fvg_size_quartiles[0.25], fvg_size_quartiles[0.75], np.inf],
        labels=["small", "medium", "large"],
    )

    # Extract time from fvg_start
    fvg_df["fvg_time"] = fvg_df.index.time

    # Calculate target price
    fvg_df["target_price"] = np.nan
    fvg_df.loc[fvg_df["fvg_type"] == 1, "target_price"] = df.loc[
        fvg_df[fvg_df["fvg_type"] == 1].index, "bullish_target"
    ]
    fvg_df.loc[fvg_df["fvg_type"] == -1, "target_price"] = df.loc[
        fvg_df[fvg_df["fvg_type"] == -1].index, "bearish_target"
    ]
    fvg_df = calculate_stop_price(df, fvg_df)

    def calculate_features(row, df):
        """Calculates FVG features.

        Args:
          row: A row from the FVG DataFrame.
          df: The original DataFrame with price data.

        Returns:
          A pandas Series containing calculated FVG features.
        """

        fvg_start = row["fvg_start"]
        fvg_end = row["fvg_end"]
        target_price = row["target_price"]
        stop_price = row["stop_price"]

        # Filter data after t_0 (common for outcome and t_1)
        df_filtered = df[df.index >= row.name]

        # Calculate t_0
        t0_index = (df_filtered["Low"] <= fvg_end) & (df_filtered["High"] >= fvg_start)
        t0 = df_filtered.index[t0_index].min() if t0_index.any() else pd.NaT

        # Calculate t_1 and outcome
        if row["fvg_type"] == 1:
            target_hit = df_filtered[df_filtered["High"] >= target_price]
            stop_hit = df_filtered[df_filtered["Low"] <= stop_price]
        else:
            target_hit = df_filtered[df_filtered["Low"] <= target_price]
            stop_hit = df_filtered[df_filtered["High"] >= stop_price]

        if not target_hit.empty and not stop_hit.empty:
            t1 = (
                target_hit.index.min()
                if target_hit.index.min() < stop_hit.index.min()
                else stop_hit.index.min()
            )
            outcome = 1 if target_hit.index.min() < stop_hit.index.min() else -1
        elif not target_hit.empty:
            t1 = target_hit.index.min()
            outcome = 1
        elif not stop_hit.empty:
            t1 = stop_hit.index.min()
            outcome = -1
        else:
            t1 = pd.NaT
            outcome = 0

        return pd.Series({"t_0": t0, "t_1": t1, "outcome": outcome})

    # Apply function to calculate features for all FVGs
    fvg_df[["t_0", "t_1", "outcome"]] = fvg_df.apply(
        calculate_features, args=(df,), axis=1, result_type="expand"
    )

    # Calculate duration ----------------------Future Version with ml already trained----------------------------------------------
    # fvg_df['duration'] = np.nan
    # fvg_df.loc[fvg_df['fvg_type'] == 1, 'duration'] = (fvg_df[fvg_df['fvg_type'] == 1]['t_1'] - fvg_df[fvg_df['fvg_type'] == 1]['t_0']).dt.total_seconds() / 60
    # fvg_df.loc[fvg_df['fvg_type'] == -1, 'duration'] = (fvg_df[fvg_df['fvg_type'] == -1]['t_1'] - fvg_df[fvg_df['fvg_type'] == -1]['t_0']).dt.total_seconds() / 60

    return fvg_df


fvg_df = calculate_fvg_features(fvg_df=fvg_df, df=df_15min)
# Extract the hour from the 'fvg_time' column
fvg_df["hour"] = fvg_df["fvg_time"].apply(lambda x: x.hour)

# Group the data by hour and outcome and count the occurrences
hourly_outcomes = (
    fvg_df.groupby(["hour", "outcome"])["fvg_type"].count().unstack(fill_value=0)
)


def create_time_series_df(fvg_df, price_df):
    # Merge fvg_df with price_df on index
    df = fvg_df.join(price_df, how="outer")

    # Fill missing values (e.g., forward fill for price data)
    df = df.fillna(method="ffill")

    return df


def normalize_features(df):
    scaler = StandardScaler()
    df[df.columns] = scaler.fit_transform(df[df.columns])
    return df


# Create a dictionary to map categories to numerical values
size_mapping = {"large": 1, "medium": 2, "small": 3}

# Apply the mapping to the 'fvg_size_category' column
fvg_df["fvg_size_category"] = fvg_df["fvg_size_category"].map(size_mapping)


# Features to normalize:
features_to_normalize = [
    "fvg_start",
    "fvg_end",
    "target_price",
    "stop_price",
    "Low",
    "High",
]

# Normalize the selected features
fvg_df_normalized = fvg_df.copy()
fvg_df_normalized[features_to_normalize] = normalize_features(
    fvg_df_normalized[features_to_normalize]
)


# Function to extract datetime features with type-checking and conversion
def extract_datetime_features(df, column_name):
    # Check if the column is already in datetime format; if not, try to convert it
    if not pd.api.types.is_datetime64_any_dtype(df[column_name]):
        try:
            # Try converting to datetime format (assuming format is HH:MM:SS)
            df[column_name] = pd.to_datetime(df[column_name], format="%H:%M:%S")
            # Extract datetime features (including hour and minute)
            df[f"{column_name}_hour_of_day"] = df[column_name].dt.hour
            df[f"{column_name}_minute_of_hour"] = df[column_name].dt.minute
        except Exception as e:
            print(f"Error converting column '{column_name}' to datetime: {e}")
            return df  # Return the original DataFrame if conversion fails
    else:
        # Extract datetime features
        df[f"{column_name}_month_of_year"] = df[column_name].dt.month
        df[f"{column_name}_week_of_month"] = (df[column_name].dt.day - 1) // 7 + 1
        df[f"{column_name}_day_of_week"] = df[
            column_name
        ].dt.dayofweek  # Monday = 0, Sunday = 6
        df[f"{column_name}_hour_of_day"] = df[column_name].dt.hour
        df[f"{column_name}_minute_of_hour"] = df[column_name].dt.minute

        df = df.drop(columns=[column_name])

    return df


# Apply the function to the 't_0' and 't_1' columns in 'fvg_df_normalized'
fvg_df_normalized = extract_datetime_features(fvg_df_normalized, "t_0")
fvg_df_normalized = extract_datetime_features(fvg_df_normalized, "t_1")
fvg_df_normalized = extract_datetime_features(fvg_df_normalized, "fvg_time")


fvg_df_normalized = fvg_df_normalized.drop(columns=["fvg_time"])


import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Flatten, Dropout
from collections import deque
import random

data = fvg_df_normalized
X = data.drop("outcome", axis=1).values
y = data["outcome"].values

# Split the data into training and testing sets
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Ensure X_train is of type float32
X_train = X_train.astype(np.float32)  # Changing the type of X_train to np.float32


# Custom environment class to represent the time series problem
class SBEnvironment:
    def __init__(self, data):
        self.data = data
        self.current_step = 0
        self.done = False

    def reset(self):
        self.current_step = 0
        self.done = False
        return self.data[self.current_step]

    def step(self, action):
        # Reward logic should be adapted based on your use case
        reward = 0
        self.current_step += 1
        if self.current_step >= len(self.data) - 1:
            self.done = True
        next_state = self.data[self.current_step]
        return next_state, reward, self.done


# Create the DQN model
def create_dqn_model(input_shape, num_actions):
    model = Sequential(
        [
            Flatten(input_shape=input_shape),
            Dense(64, activation="relu"),
            Dropout(0.2),
            Dense(64, activation="relu"),
            Dropout(0.2),
            Dense(num_actions, activation="linear"),
        ]
    )
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss="mse")
    return model


# Parameters
num_actions = 3  # actions: hold, buy, sell
input_shape = (X_train.shape[1],)  # Assuming features are structured as rows
gamma = 0.95
epsilon = 1.0
epsilon_min = 0.01
epsilon_decay = 0.995
batch_size = 32
memory = deque(maxlen=2000)

# Initialize the environment and model
env = SBEnvironment(X_train)
model = create_dqn_model(input_shape=(X_train.shape[1],), num_actions=num_actions)

# Training loop
for episode in range(20):  # Number of episodes
    state = env.reset()
    state = np.reshape(state, [1, X_train.shape[1]])
    total_reward = 0

    while not env.done:
        if np.random.rand() <= epsilon:
            action = np.random.randint(0, num_actions)
        else:
            action = np.argmax(
                model.predict(state.astype(np.float32), verbose=0)
            )  # Changing the type of state to np.float32

        next_state, reward, done = env.step(action)
        next_state = np.reshape(next_state, [1, X_train.shape[1]])
        memory.append((state, action, reward, next_state, done))

        state = next_state
        total_reward += reward

        if len(memory) > batch_size:
            minibatch = random.sample(memory, batch_size)
            for s, a, r, s_next, d in minibatch:
                target = r
                if not d:
                    target = r + gamma * np.amax(model.predict(s_next, verbose=0))
                target_f = model.predict(s, verbose=0)
                target_f[0][a] = target
                model.fit(s, target_f, epochs=1, verbose=0)

        if epsilon > epsilon_min:
            epsilon *= epsilon_decay

    print(f"Episode {episode+1}: Total Reward: {total_reward}")


# Evaluate the model on the test set
test_predictions = model.predict(X_test)
print("Test predictions:", test_predictions)

# Save the model
model.save("dqn_SB_model.keras")
