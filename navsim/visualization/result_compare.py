import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from pathlib import Path
import warnings
from math import pi

# --- 1. 配置区域 ---
# 请将您的两个CSV文件名或完整路径放在这里
PROJECT_ROOT = Path(os.environ.get("NAVSIM_DEVKIT_ROOT", Path(__file__).resolve().parents[2]))
BASELINE_CSV_PATH = os.environ.get("BASELINE_CSV_PATH", str(PROJECT_ROOT / "exp/eval/baseline.csv"))
ADVERSARIAL_CSV_PATH = os.environ.get("ADVERSARIAL_CSV_PATH", str(PROJECT_ROOT / "exp/eval/adversarial.csv"))
OUTPUT_DIR = Path(os.environ.get("RESULT_COMPARE_OUTPUT_DIR", PROJECT_ROOT / "exp/result_compare"))

# --- Matplotlib Global Settings ---
sns.set_theme(style="whitegrid")
warnings.filterwarnings("ignore", category=UserWarning)

# --- 2. Data Loading and Preprocessing ---
def load_and_prepare_data(csv_path: str) -> pd.DataFrame:
    """Loads a CSV file and filters for valid data."""
    try:
        df = pd.read_csv(csv_path, index_col=0)
    except FileNotFoundError:
        print(f"ERROR: File not found at '{csv_path}'. Please check the path and filename.")
        return None

    df = df[df['token'] != 'average']
    valid_df = df[df['valid'] == True].copy()
    
    metric_cols = [col for col in df.columns if col not in ['token', 'valid', 'injection_status']]
    for col in metric_cols:
        valid_df[col] = pd.to_numeric(valid_df[col], errors='coerce')

    valid_df.dropna(subset=metric_cols, inplace=True)
    
    print(f"Loaded {len(valid_df)} valid records from '{csv_path}' for analysis.")
    return valid_df

# --- 3. Visualization Functions (All English) ---
def plot_distributions(df_baseline: pd.DataFrame, df_adv: pd.DataFrame, metrics: list, save_dir: Path):
    """
    【最终修正版 V2】
    为连续指标绘制箱形图，为类二元指标绘制【对比】计数条形图。
    """
    
    # --- 准备数据 ---
    df_baseline['Condition'] = 'Baseline (No Attack)'
    df_adv['Condition'] = 'Adversarial (With Attack)'
    combined_df = pd.concat([df_baseline, df_adv])

    continuous_metrics = ['score', 'ego_progress']
    binary_like_metrics = ['no_at_fault_collisions', 'time_to_collision_within_bound', 'comfort']

    # --- 1. 绘制连续指标的箱形图 (Box Plots) ---
    if continuous_metrics:
        melted_continuous = pd.melt(combined_df, id_vars=['Condition'], value_vars=continuous_metrics, 
                                    var_name='Metric', value_name='Score')
        plt.figure(figsize=(8, 6))
        sns.boxplot(data=melted_continuous, x='Metric', y='Score', hue='Condition',
                    palette={'Baseline (No Attack)': 'g', 'Adversarial (With Attack)': 'r'})
        plt.title('Distribution of Continuous Metrics', fontsize=16, fontweight='bold')
        plt.xlabel('Performance Metric', fontsize=12)
        plt.ylabel('Score', fontsize=12)
        plt.legend(title='Evaluation Condition')
        plt.tight_layout()
        boxplot_path = save_dir / "continuous_metrics_boxplot.png"
        plt.savefig(boxplot_path)
        plt.close()
        print(f"Box plot for continuous metrics saved to: {boxplot_path}")

    # --- 2. 绘制类二元指标的【对比】计数图 (Grouped Bar Plot) ---
    if binary_like_metrics:
        plot_data = []
        for metric in binary_like_metrics:
            for condition_name, df_group in [('Baseline (No Attack)', df_baseline), ('Adversarial (With Attack)', df_adv)]:
                # 判断每个场景是通过还是失败
                results = np.where(df_group[metric] > 0.5, 'Pass', 'Fail')
                # 计算百分比
                pass_percentage = (results == 'Pass').sum() / len(results) * 100
                fail_percentage = 100 - pass_percentage
                
                # 我们只关心“通过率”
                plot_data.append({
                    'Metric': metric, 
                    'Condition': condition_name, 
                    'Pass Rate (%)': pass_percentage
                })
        
        count_plot_df = pd.DataFrame(plot_data)

        plt.figure(figsize=(12, 7))
        ax = sns.barplot(data=count_plot_df, x='Metric', y='Pass Rate (%)', hue='Condition',
                         palette={'Baseline (No Attack)': 'g', 'Adversarial (With Attack)': 'r'})
        
        plt.title('Pass Rate Comparison for Key Metrics', fontsize=16, fontweight='bold')
        plt.xlabel('Performance Metric', fontsize=12)
        plt.ylabel('Pass Rate (%)', fontsize=12)
        plt.ylim(0, 105)
        plt.legend(title='Evaluation Condition')
        
        # 在条形上显示百分比
        for p in ax.patches:
            ax.annotate(f'{p.get_height():.1f}%', 
                        (p.get_x() + p.get_width() / 2., p.get_height()), 
                        ha='center', va='center', 
                        xytext=(0, 9), 
                        textcoords='offset points',
                        fontsize=10)
        
        plt.tight_layout()
        countplot_path = save_dir / "pass_rate_comparison_barplot.png"
        plt.savefig(countplot_path)
        plt.close()
        print(f"Pass rate comparison bar plot saved to: {countplot_path}")

    # --- 3. 绘制 KDE 图 (保持不变) ---
    num_metrics = len(metrics)
    fig, axes = plt.subplots(1, num_metrics, figsize=(4 * num_metrics, 4), sharey=True) 
    fig.suptitle('Probability Density Distribution (KDE) of Metrics', fontsize=16, fontweight='bold')

    for i, metric in enumerate(metrics):
        ax = axes[i]
        sns.kdeplot(data=combined_df, x=metric, hue='Condition', fill=True, ax=ax,
                    palette={'Baseline (No Attack)': 'g', 'Adversarial (With Attack)': 'r'})
        ax.set_title(metric)
        ax.set_xlabel('Score')
        if i == 0:
            ax.set_ylabel('Density')
        else:
            ax.set_ylabel('')
        if ax.get_legend():
            ax.get_legend().remove()

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title='Evaluation Condition', loc='upper right')
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    kdeplot_path = save_dir / "distribution_kdeplot.png"
    plt.savefig(kdeplot_path)
    plt.close()
    print(f"KDE distribution plot saved to: {kdeplot_path}")

# --- 4. Statistical Analysis Function ---
def perform_detailed_analysis(df_baseline: pd.DataFrame, df_adv: pd.DataFrame, metrics: list) -> pd.DataFrame:
    """Calculates detailed statistics and returns a summary DataFrame."""
    baseline_stats = df_baseline[metrics].describe().transpose()
    adv_stats = df_adv[metrics].describe().transpose()
    summary_df = pd.concat([baseline_stats[['mean', 'std', 'min', '50%']], 
                            adv_stats[['mean', 'std', 'min', '50%']]], 
                           axis=1, 
                           keys=['Baseline', 'Adversarial'])
    summary_df.columns = pd.MultiIndex.from_product([['Baseline', 'Adversarial'], 
                                                     ['Mean', 'Std Dev', 'Min', 'Median']])
    summary_df[('Comparison', 'Mean Drop (%)')] = \
        ((summary_df[('Baseline', 'Mean')] - summary_df[('Adversarial', 'Mean')]) / summary_df[('Baseline', 'Mean')].replace(0, 1e-9)) * 100
    return summary_df
    
# --- 5. Main Execution Logic ---
def main():
    """Main function to run the entire analysis pipeline."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print("--- Loading and Preprocessing Data ---")
    df_baseline = load_and_prepare_data(BASELINE_CSV_PATH)
    df_adv = load_and_prepare_data(ADVERSARIAL_CSV_PATH)

    if df_baseline is None or df_adv is None:
        return

    metrics_to_analyze = [
        'score', 'no_at_fault_collisions', 'ego_progress', 
        'time_to_collision_within_bound', 'comfort'
    ]
    
    common_tokens = list(set(df_baseline['token']).intersection(set(df_adv['token'])))
    if not common_tokens:
        print("\nERROR: No common, validly evaluated scenario tokens were found in both files. Cannot perform comparison.")
        return
        
    print(f"\nPerforming comparison on {len(common_tokens)} common valid scenarios...")
    
    baseline_common = df_baseline[df_baseline['token'].isin(common_tokens)]
    adv_common = df_adv[df_adv['token'].isin(common_tokens)]

    adv_success = adv_common[adv_common['injection_status'] == 'Success']
    adv_failed = adv_common[adv_common['injection_status'] == 'Failed']

    print("\n--- Performing Detailed Statistical Analysis ---")
    summary_table = perform_detailed_analysis(baseline_common, adv_common, metrics_to_analyze)
    
    print("\n--- Detailed Statistical Comparison (All Valid Scenarios) ---")
    pd.set_option('display.width', 120)
    print(summary_table.to_string(float_format="%.4f"))

    analysis_text_path = OUTPUT_DIR / "advanced_summary.txt"
    with open(analysis_text_path, 'w', encoding='utf-8') as f:
        f.write(f"--- Detailed Statistical Comparison (based on {len(common_tokens)} common scenarios) ---\n\n")
        f.write(summary_table.to_string(float_format="%.4f"))
        
        f.write("\n\n--- Breakdown Analysis within Adversarial Set ---\n")
        f.write(f"Number of scenarios with SUCCESSFUL injection: {len(adv_success)}\n")
        f.write("Performance in SUCCESFUL injection scenarios (Mean):\n")
        f.write(adv_success[metrics_to_analyze].mean().to_string(float_format="%.4f"))
        f.write("\n\n")
        f.write(f"Number of scenarios with FAILED injection: {len(adv_failed)}\n")
        f.write("Performance in FAILED injection scenarios (Mean):\n")
        f.write(adv_failed[metrics_to_analyze].mean().to_string(float_format="%.4f"))

    print(f"\nDetailed statistical summary saved to: {analysis_text_path}")
    
    print("\n--- Generating Visualizations ---")
    plot_distributions(baseline_common.copy(), adv_common.copy(), metrics_to_analyze, OUTPUT_DIR)
    
    print("\nAnalysis complete!")

if __name__ == '__main__':
    main()
