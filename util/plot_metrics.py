import os
import sys
import csv
import yaml
import matplotlib.pyplot as plt
import numpy as np

def apply_dynamic_log_scale(ax, data1, data2=None):
    """
    Applies a dynamic logarithmic scale to the axis depending on whether
    the data is crowded near the minimum or maximum values.
    """
    import matplotlib.ticker as ticker
    import numpy as np
    
    all_data = [x for x in data1 if not np.isnan(x)]
    if data2:
        all_data.extend([x for x in data2 if not np.isnan(x)])
    if not all_data:
        return
        
    min_val = min(all_data)
    max_val = max(all_data)
    
    # If there's barely any variation, don't apply log scale
    if max_val - min_val < 1e-6:
        return
        
    median_val = np.median(all_data)
    mid_point = (min_val + max_val) / 2.0
    
    diff = max_val - min_val
    p_max = int(np.ceil(np.log10(diff))) if diff > 0 else 0
    
    def tick_fmt(x, pos):
        return f"{x:.5g}"
    
    # Determine which side the entries are crowded to
    if median_val <= mid_point:
        # Crowded near the minimum value -> Standard log scale
        if min_val > 0 and (max_val / min_val > 10):
            ax.set_yscale('log')
        else:
            # Shift values to be positive for the log transformation
            offset = -min_val + 1e-3 if min_val <= 0 else 0
            def forward(a): return np.log10(a + offset)
            def inverse(a): return 10**(a) - offset
            ax.set_yscale('function', functions=(forward, inverse))
            
            # Generate ticks at powers of 10 away from the min_val
            ticks = [min_val + 10**p for p in range(p_max, -4, -1)]
            ticks = sorted([t for t in ticks if t <= max_val])
            
            # Ensure the max boundary is labeled if there's a visual gap
            if ticks and np.log10(max_val + offset) - np.log10(ticks[-1] + offset) > 0.3:
                ticks.append(max_val)
            
            ax.yaxis.set_major_locator(ticker.FixedLocator(ticks))
            ax.yaxis.set_major_formatter(ticker.FuncFormatter(tick_fmt))
    else:
        # Crowded near the maximum value -> Reflected (inverted) log scale
        offset = max_val + 1e-3
        def forward(a): return -np.log10(offset - a)
        def inverse(a): return offset - 10**(-a)
        ax.set_yscale('function', functions=(forward, inverse))
        
        # Generate ticks at powers of 10 away from the max_val
        ticks = [max_val - 10**p for p in range(p_max, -4, -1)]
        ticks = sorted([t for t in ticks if t >= min_val])
        
        # Ensure the min boundary is labeled if there's a visual gap
        if ticks and np.log10(offset - min_val) - np.log10(offset - ticks[0]) > 0.3:
            ticks.insert(0, min_val)
            
        ax.yaxis.set_major_locator(ticker.FixedLocator(ticks))
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(tick_fmt))

# Resolve paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CURRENT_DIR)
sys.path.append(BASE_DIR)

def main():
    # Load config
    config = {}
    for conf_file in ["config/config_general.yaml", "config/config_ml.yaml"]:
        path = os.path.join(BASE_DIR, conf_file)
        if os.path.exists(path):
            with open(path, "r") as f:
                config.update(yaml.safe_load(f))
                
    # Training paths
    DATA_DIR = config["general_settings"]["data_dir"]
    STATISTICS_DIR = os.path.join(DATA_DIR, "statistics")
    TRAINING_LOG_PATH = os.path.join(STATISTICS_DIR, "training_log.csv")
    PLOT_PATH = os.path.join(DATA_DIR, "training_plots", "training_loss_plot_from_log.png")

    PLOT_MIN_GAP_CLOSED = config.get("training_parameters", {}).get("plot_min_gap_closed", 0.0)
    
    if not os.path.exists(TRAINING_LOG_PATH):
        print(f"Log file not found at {TRAINING_LOG_PATH}")
        return

    epochs = []
    train_losses = []
    train_gaps = []
    train_rel_closes = []
    
    val_epochs = []
    val_losses = []
    val_gaps = []
    val_rel_closes = []

    has_labels_and_bounds = False

    print(f"Reading log file: {TRAINING_LOG_PATH}")
    with open(TRAINING_LOG_PATH, mode="r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epoch_val = int(row["epoch"])
            
            if row["train_loss"] == "None" or not row["train_loss"]:
                current_epoch = 0
            else:
                current_epoch = epoch_val
                
            # Process Train Metrics
            if row["train_loss"] and row["train_loss"] != "None":
                epochs.append(current_epoch)
                train_losses.append(float(row["train_loss"]))
                
                if row["train_gap_closed"] and row["train_gap_closed"] != "None":
                    train_gaps.append(float(row["train_gap_closed"]))
                    has_labels_and_bounds = True
                else:
                    train_gaps.append(float("nan"))
                    
                if row["train_rel_closeness"] and row["train_rel_closeness"] != "None":
                    train_rel_closes.append(float(row["train_rel_closeness"]))
                else:
                    train_rel_closes.append(float("nan"))

            # Process Validation Metrics
            if row["val_loss"] and row["val_loss"] != "None":
                val_epochs.append(current_epoch)
                val_losses.append(float(row["val_loss"]))
                
                if row["val_gap_closed"] and row["val_gap_closed"] != "None":
                    val_gaps.append(float(row["val_gap_closed"]))
                    has_labels_and_bounds = True
                else:
                    val_gaps.append(float("nan"))
                    
                if row["val_rel_closeness"] and row["val_rel_closeness"] != "None":
                    val_rel_closes.append(float(row["val_rel_closeness"]))
                else:
                    val_rel_closes.append(float("nan"))

    if not epochs and not val_epochs:
        print("No valid data found in log file.")
        return
        
        print(f"Generating plots...")
    os.makedirs(os.path.dirname(PLOT_PATH), exist_ok=True)
    
    def generate_and_save_plot(use_log_scale, save_path):
        if has_labels_and_bounds:
            fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 15), sharex=True)
        else:
            fig, ax1 = plt.subplots(1, 1, figsize=(10, 5))
        
        # Plot 1: Losses
        if train_losses:
            ax1.plot(epochs, train_losses, label="Train Loss", marker="o", color="blue")
        if val_losses:
            ax1.plot(val_epochs, val_losses, label="Validation Loss", marker="s", color="orange")
            ax1.set_title("Training and Validation Loss")
        else:
            ax1.set_title("Training Loss")
        ax1.set_ylabel("Avg Lagrangian Bound")
        
        if has_labels_and_bounds:
            ax1.legend()
        else:
            ax1.set_xlabel("Epoch")
            ax1.legend()
        ax1.grid(True, linestyle="--", alpha=0.7)
        
        if use_log_scale:
            apply_dynamic_log_scale(ax1, train_losses, val_losses)
        
        if has_labels_and_bounds:
            # Plot 2: Relative Closeness (Swapped to 2nd position)
            filtered_train_rel = [g if g >= 0 else float("nan") for g in train_rel_closes]
            if filtered_train_rel:
                ax2.plot(epochs, filtered_train_rel, label="Train Rel Closeness", marker="o", color="blueviolet")
            if val_rel_closes:
                filtered_val_rel = [g if g >= 0 else float("nan") for g in val_rel_closes]
                ax2.plot(val_epochs, filtered_val_rel, label="Validation Rel Closeness", marker="s", color="darkorange")
                
            if use_log_scale:
                apply_dynamic_log_scale(ax2, filtered_train_rel, val_rel_closes)
            
            ax2.set_title("Relative Closeness to Optimal")
            ax2.set_ylabel("Relative Closeness (%)")
            ax2.legend()
            ax2.grid(True, linestyle="--", alpha=0.7)
            
            # Plot 3: Gap Closed (Swapped to 3rd position)
            filtered_train_gaps = [g if g >= 0 else float("nan") for g in train_gaps]
            if filtered_train_gaps:
                ax3.plot(epochs, filtered_train_gaps, label="Train Gap Closed", marker="o", color="green")
            if val_gaps:
                filtered_val_gaps = [g if g >= 0 else float("nan") for g in val_gaps]
                ax3.plot(val_epochs, filtered_val_gaps, label="Validation Gap Closed", marker="s", color="red")
            
            ax3.set_title("Gap Closed Percentage")
            ax3.set_xlabel("Epoch")
            ax3.set_ylabel("Gap Closed (%)")
            ax3.set_ylim(bottom=PLOT_MIN_GAP_CLOSED)
            ax3.legend()
            ax3.grid(True, linestyle="--", alpha=0.7)
        
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
        
        print(f"Plot saved successfully to {save_path}")

    # Extract base and extension to save two files
    base_name, ext = os.path.splitext(PLOT_PATH)
    
    # Save log scale plot
    generate_and_save_plot(use_log_scale=True, save_path=base_name + "_log" + ext)
    
    # Save linear scale plot
    generate_and_save_plot(use_log_scale=False, save_path=base_name + "_linear" + ext)


if __name__ == "__main__":
    main()
