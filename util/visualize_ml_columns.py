"""
Generates ML column ratio plots from per-instance ml_columns JSON files.

Plots the average ratio ml_basic / rows per pricing iteration for each experiment.
"""
import json
import yaml
import sys
from pathlib import Path
import matplotlib.pyplot as plt


def load_config():
    """Loads settings from configuration YAML files."""
    config = {}
    for conf_file in ["config/config_general.yaml", "config/config_data.yaml"]:
        if Path(conf_file).exists():
            with open(conf_file, "r") as f:
                config.update(yaml.safe_load(f))
    return config


def plot_ml_columns_ratio(ml_cols_dir: Path, output_path: Path):
    """Plots average ml_basic / rows ratio per pricing iteration for each experiment.

    Args:
        ml_cols_dir: Path to the ml_columns directory containing experiment subdirectories.
        output_path: Path to save the output plot image.
    """
    plt.figure(figsize=(12, 7))
    has_data = False

    for exp_subdir in sorted(ml_cols_dir.iterdir()):
        if not exp_subdir.is_dir():
            continue

        experiment_name = exp_subdir.name
        json_files = list(exp_subdir.glob("*_ml_columns.json"))
        if not json_files:
            continue

        iteration_ratios = []

        for json_path in sorted(json_files):
            try:
                with open(json_path, "r") as f:
                    data = json.load(f)
            except (FileNotFoundError, json.JSONDecodeError) as e:
                print(f"  [!] Warning: could not read {json_path}: {e}")
                continue

            iterations = data.get("iterations", [])
            for i, it in enumerate(iterations):
                ml_basic = it.get("ml_basic", 0)
                rows = it.get("rows", 0)
                ratio = ml_basic / rows if rows > 0 else 0.0
                
                while len(iteration_ratios) <= i:
                    iteration_ratios.append([])
                iteration_ratios[i].append(ratio)

        if not iteration_ratios:
            continue

        avg_ratios = []
        for ratios in iteration_ratios:
            if ratios:
                avg_ratios.append(sum(ratios) / len(ratios))
            else:
                avg_ratios.append(0.0)

        x = list(range(1, len(avg_ratios) + 1))
        plt.plot(x, avg_ratios, marker="o", markersize=3, linewidth=1.2, label=experiment_name, alpha=0.8)
        has_data = True

    if not has_data:
        print("  No valid ml_columns data found. Skipping plot.")
        plt.close()
        return

    plt.xlabel("Column Generation Iteration")
    plt.ylabel("Average ML Columns / Rows Ratio")
    plt.title("Average ML Column Ratio per Pricing Iteration")
    plt.legend(fontsize="small", loc="best")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"  Saved ml_columns ratio plot to {output_path}")


def main():
    """Reads ml_columns directories and generates visualization."""
    config = load_config()
    data_dir = Path(config.get('general_settings', {}).get('data_dir', '.'))
    exp_dir = data_dir / "experiments"
    ml_cols_dir = exp_dir / "ml_columns"
    vis_dir = data_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    if not ml_cols_dir.is_dir():
        print(f"No ml_columns directory found at {ml_cols_dir}. Nothing to visualize.")
        return

    output_path = vis_dir / "ml_columns_ratio.png"
    plot_ml_columns_ratio(ml_cols_dir, output_path)


if __name__ == "__main__":
    main()
