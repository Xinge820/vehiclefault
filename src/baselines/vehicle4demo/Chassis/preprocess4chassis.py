import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


# ==========================================
# 1. 模拟生成原始数据 
# ==========================================
def generate_mock_data():
    np.random.seed(42)
    time_steps = 2000

    def generate_scenario(label, base_pressure=6.0, base_temp=60.0, base_vib=0.1):
        df = pd.DataFrame({
            'v': np.random.normal(80, 2, time_steps),
            'steer': np.random.normal(0, 1, time_steps),
            'P_rl': np.random.normal(base_pressure, 0.1, time_steps),
            'P_rr': np.random.normal(base_pressure, 0.1, time_steps),
            'T_hub_l': np.random.normal(base_temp, 2, time_steps),
            'T_hub_r': np.random.normal(base_temp, 2, time_steps),
            'T_disc_l': np.random.normal(base_temp + 10, 5, time_steps),
            'T_disc_r': np.random.normal(base_temp + 10, 5, time_steps),
            'Vib_hub_l': np.abs(np.random.normal(base_vib, 0.05, time_steps)),
            'Vib_hub_r': np.abs(np.random.normal(base_vib, 0.05, time_steps)),
            'label': label
        })
        return df

    df_0 = generate_scenario(0)  # 场景0: 正常
    df_1 = generate_scenario(1)  # 场景1: 左后悬架漏气
    df_1['P_rl'] = df_1['P_rl'] - np.linspace(0, 1.5, time_steps) + np.sin(np.linspace(0, 20 * np.pi, time_steps)) * 0.3
    df_2 = generate_scenario(2)  # 场景2: 轮毂轴承磨损
    df_2['Vib_hub_l'] = df_2['Vib_hub_l'] + np.linspace(0, 0.8, time_steps)
    df_2['T_hub_l'] = df_2['T_hub_l'] + np.linspace(0, 20, time_steps)
    df_3 = generate_scenario(3)  # 场景3: 制动卡滞
    df_3['T_disc_r'] = df_3['T_disc_r'] + np.linspace(0, 60, time_steps)

    df_all = pd.concat([df_0, df_1, df_2, df_3], ignore_index=True)
    df_all.to_csv('simulated_chassis_data.csv', index=False)
    print("-> 1. 模拟数据已生成并保存为 simulated_chassis_data.csv")
    return df_all


# ==========================================
# 2. 核心预处理模块 (Data Preprocessing)
# ==========================================
def preprocess_chassis_data(csv_path):
    df = pd.read_csv(csv_path)

    # (a) 领域知识特征工程：构造物理差值特征
    # 底盘系统大多呈左右对称设计，不对称的差值（Diff）是极其敏感的故障早期指标
    df['P_diff'] = df['P_rl'] - df['P_rr']
    df['T_hub_diff'] = df['T_hub_l'] - df['T_hub_r']
    df['T_disc_diff'] = df['T_disc_l'] - df['T_disc_r']
    df['Vib_diff'] = df['Vib_hub_l'] - df['Vib_hub_r']

    # (b) 滑动窗口平滑 (去噪)
    # 悬架气压和温度是慢变系统，存在传感器高频白噪声，此处使用均值滤波平滑
    smooth_cols = ['P_rl', 'P_rr', 'T_hub_l', 'T_hub_r', 'T_disc_l', 'T_disc_r']
    df[smooth_cols] = df[smooth_cols].rolling(window=10, min_periods=1).mean()

    # 提取特征与标签
    feature_cols = [c for c in df.columns if c != 'label']
    X_raw = df[feature_cols].values
    y_raw = df['label'].values

    # (c) Z-Score 标准化
    # 气压是 Bar，温度是 °C，振动是 g，需要消除量纲影响，防止模型只关注数值偏大的特征
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    return X_scaled, y_raw, feature_cols


# ==========================================
# 3. 时序窗口划分 (Sliding Window)
# ==========================================
def create_sliding_windows(X, y, window_size=64, step=16):
    """
    将连续的时序数据切分为固定长度的窗口（Patch）
    window_size: 每个样本包含的时间步长（例如64个连续周期）
    step: 窗口滑动的步长，小于window_size则数据会有重叠（数据增强）
    """
    X_win, y_win = [], []
    for i in range(0, len(X) - window_size, step):
        X_win.append(X[i:i + window_size])
        # 标签通常取该窗口末尾时刻的系统状态，或取该窗口内最多的状态(众数)
        y_win.append(y[i + window_size - 1])
    return np.array(X_win), np.array(y_win)


# ==========================================
# 4. 执行主流程
# ==========================================
if __name__ == "__main__":
    generate_mock_data()

    # 预处理
    X_scaled, y_raw, feature_names = preprocess_chassis_data('simulated_chassis_data.csv')
    print(f"-> 2. 特征工程与标准化完成，当前特征数: {len(feature_names)}")

    # 切分时间窗口
    WINDOW_SIZE = 64
    STEP_SIZE = 16
    X_win, y_win = create_sliding_windows(X_scaled, y_raw, window_size=WINDOW_SIZE, step=STEP_SIZE)
    print(f"-> 3. 时间窗口切分完成，张量形状 (样本数, 时间步, 特征维): {X_win.shape}")

    # 划分训练集、测试集 (注意加上 stratify 保证各类别样本均衡)
    X_train, X_test, y_train, y_test = train_test_split(
        X_win, y_win, test_size=0.2, random_state=42, stratify=y_win
    )

    # 保存 Numpy Array 供 PyTorch / TensorFlow 训练使用
    np.save('X_train.npy', X_train)
    np.save('y_train.npy', y_train)
    np.save('X_test.npy', X_test)
    np.save('y_test.npy', y_test)

    print(f"-> 4. 数据集保存完毕！")
    print(f"   [Train] X: {X_train.shape}, y: {y_train.shape}")
    print(f"   [Test]  X: {X_test.shape}, y: {y_test.shape}")