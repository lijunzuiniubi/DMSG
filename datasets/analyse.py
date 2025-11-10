import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
import re

# 设置中文字体（可选）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_and_process_gpu_log(file_path, model_name):
    """
    加载并处理GPU日志文件，自动适应不同的列名格式
    """
    # 读取CSV文件，跳过可能的标题行
    try:
        df = pd.read_csv(file_path)
    except:
        # 如果读取失败，尝试跳过前几行
        df = pd.read_csv(file_path, skiprows=1)

    # 打印列名以便调试
    print(f"文件 '{file_path}' 的列名: {list(df.columns)}")

    # 自动检测列名
    mem_used_col = None
    mem_total_col = None
    timestamp_col = None

    for col in df.columns:
        col_lower = col.lower()
        if 'used' in col_lower and ('memory' in col_lower or 'mem' in col_lower):
            mem_used_col = col
        elif 'total' in col_lower and ('memory' in col_lower or 'mem' in col_lower):
            mem_total_col = col
        elif 'time' in col_lower or 'date' in col_lower:
            timestamp_col = col

    # 如果自动检测失败，使用默认列名
    if mem_used_col is None:
        mem_used_col = df.columns[1] if len(df.columns) > 1 else df.columns[0]
    if mem_total_col is None:
        mem_total_col = df.columns[2] if len(df.columns) > 2 else df.columns[0]
    if timestamp_col is None:
        timestamp_col = df.columns[0]

    print(f"使用列: 时间戳='{timestamp_col}', 已用显存='{mem_used_col}', 总显存='{mem_total_col}'")

    # 清理数据：去除单位并将字符串转换为数值
    def clean_memory_value(val):
        if isinstance(val, str):
            # 移除所有非数字字符（除了小数点和负号）
            cleaned = re.sub(r'[^\d.]', '', val)
            return int(float(cleaned)) if cleaned else 0
        return int(val)

    df['memory_used'] = df[mem_used_col].apply(clean_memory_value)
    df['memory_total'] = df[mem_total_col].apply(clean_memory_value)

    # 计算显存占用率 (%)
    df['memory_usage'] = df['memory_used'] / df['memory_total'] * 100

    # 转换时间戳
    try:
        df['timestamp'] = pd.to_datetime(df[timestamp_col])
    except:
        # 如果时间戳转换失败，使用简单的序号
        df['timestamp'] = range(len(df))

    # 计算相对于开始时间的时间偏移（秒）
    if pd.api.types.is_datetime64_any_dtype(df['timestamp']):
        start_time = df['timestamp'].iloc[0]
        df['time_elapsed'] = (df['timestamp'] - start_time).dt.total_seconds()
    else:
        df['time_elapsed'] = df['timestamp']

    # 添加模型名称列
    df['model'] = model_name

    return df


def plot_comparison(model1_df, model2_df, model1_name, model2_name):
    """
    绘制两个模型GPU使用情况的对比图
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    # fig.suptitle('GPU Memory Usage Comparison', fontsize=16, fontweight='bold')

    # 设置颜色
    color1, color2 = '#1f77b4', '#ff7f0e'

    # 1. 显存占用率随时间变化曲线
    axes[0, 0].plot(model1_df['time_elapsed'], model1_df['memory_usage'],
                    label=model1_name, color=color1, alpha=0.8)
    axes[0, 0].plot(model2_df['time_elapsed'], model2_df['memory_usage'],
                    label=model2_name, color=color2, alpha=0.8)
    axes[0, 0].set_xlabel('Time (seconds)')
    axes[0, 0].set_ylabel('GPU Memory Usage (%)')
    axes[0, 0].set_title('GPU Memory usage changes over time')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # 2. 显存使用量随时间变化曲线
    axes[0, 1].plot(model1_df['time_elapsed'], model1_df['memory_used'],
                    label=model1_name, color=color1, alpha=0.8)
    axes[0, 1].plot(model2_df['time_elapsed'], model2_df['memory_used'],
                    label=model2_name, color=color2, alpha=0.8)
    axes[0, 1].set_xlabel('Time (seconds)')
    axes[0, 1].set_ylabel('GPU Memory Usage (MiB)')
    axes[0, 1].set_title('GPU Memory usage changes over time')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 3. 峰值和平均显存占用率对比
    metrics = ['Peak Memory Usage', 'Average Memory Usage']
    model1_metrics = [
        model1_df['memory_usage'].max(),
        model1_df['memory_usage'].mean()
    ]
    model2_metrics = [
        model2_df['memory_usage'].max(),
        model2_df['memory_usage'].mean()
    ]

    x = np.arange(len(metrics))
    width = 0.35

    axes[1, 0].bar(x - width / 2, model1_metrics, width, label=model1_name, color=color1, alpha=0.8)
    axes[1, 0].bar(x + width / 2, model2_metrics, width, label=model2_name, color=color2, alpha=0.8)
    axes[1, 0].set_xlabel('Metrics')
    axes[1, 0].set_ylabel('Memory Usage (%)')
    axes[1, 0].set_title('Peak and Average Memory Usage Comparison')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(metrics)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3, axis='y')

    # 在柱状图上添加数值标签
    for i, v in enumerate(model1_metrics):
        axes[1, 0].text(i - width / 2, v + 0.5, f'{v:.1f}%', ha='center', va='bottom')
    for i, v in enumerate(model2_metrics):
        axes[1, 0].text(i + width / 2, v + 0.5, f'{v:.1f}%', ha='center', va='bottom')

    # 4. 显存使用量分布箱线图
    boxplot_data = [
        model1_df['memory_usage'],
        model2_df['memory_usage']
    ]
    axes[1, 1].boxplot(boxplot_data, labels=[model1_name, model2_name])
    axes[1, 1].set_ylabel('Memory Usage (%)')
    axes[1, 1].set_title('Memory Usage Distribution Box Plot')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('gpu_memory_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 打印统计信息
    print(f"\n{model1_name} Statistics:")
    print(f"  Peak Memory Usage: {model1_df['memory_usage'].max():.2f}%")
    print(f"  Average Memory Usage: {model1_df['memory_usage'].mean():.2f}%")
    print(f"  Peak Memory Used: {model1_df['memory_used'].max():.0f} MiB")
    print(f"  Average Memory Used: {model1_df['memory_used'].mean():.0f} MiB")

    print(f"\n{model2_name} Statistics:")
    print(f"  Peak Memory Usage: {model2_df['memory_usage'].max():.2f}%")
    print(f"  Average Memory Usage: {model2_df['memory_usage'].mean():.2f}%")
    print(f"  Peak Memory Used: {model2_df['memory_used'].max():.0f} MiB")
    print(f"  Average Memory Used: {model2_df['memory_used'].mean():.0f} MiB")

    # Calculate memory savings
    peak_saving = model1_df['memory_used'].max() - model2_df['memory_used'].max()
    avg_saving = model1_df['memory_used'].mean() - model2_df['memory_used'].mean()

    print(f"\nComparison Results:")
    print(f"  Peak Memory Usage Difference: {peak_saving:.0f} MiB")
    print(f"  Average Memory Usage Difference: {avg_saving:.0f} MiB")


# 主函数
def main():
    # 文件路径和模型名称
    file1_path = "/home/user/li/COSeg-main/gpu_memory_log.csv"  # 替换为你的第一个CSV文件路径
    file2_path = "/home/user/li/COSeg-main/s31_1w1s_gpu_memory_log_alter_128.csv"  # 替换为你的第二个CSV文件路径
    model1_name = "origin"  # 替换为你的第一个模型名称
    model2_name = "alter"  # 替换为你的第二个模型名称

    # 加载和处理数据
    model1_df = load_and_process_gpu_log(file1_path, model1_name)
    model2_df = load_and_process_gpu_log(file2_path, model2_name)

    # 绘制对比图
    plot_comparison(model1_df, model2_df, model1_name, model2_name)


if __name__ == "__main__":
    main()