import os
import json
import yaml
import torch
from concurrent.futures import ProcessPoolExecutor, as_completed
import matplotlib.pyplot as plt
import numpy as np
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CURRENT_DIR)
sys.path.append(BASE_DIR)

from src_ml.input_graph import create_bipartite_graph
from src_ml.model import LagrangianMultiplierModel
from src_ml.loss_mc import BatchedSubgradientLoss, worker_init
from src_ml.train_model import compute_batch_gap_closed, ensure_feature_jsons
from torch_geometric.data import Batch

# Load config
config = {}
for conf_file in ["config/config_general.yaml", "config/config_ml.yaml"]:
    path = os.path.join(BASE_DIR, conf_file)
    if os.path.exists(path):
        with open(path, 'r') as f:
            config.update(yaml.safe_load(f))

DATA_DIR = config['general_settings']['data_dir']
NUM_CORES = config['general_settings']['num_cores']
BATCH_SIZE = config['general_settings']['gpu_batch_size']
WEIGHTS_FILENAME = config['general_settings'].get('weights_filename', 'gaptest1.pth')
WEIGHTS_PATH = os.path.join(DATA_DIR, "weights", WEIGHTS_FILENAME)

LP_DIR = os.path.join(DATA_DIR, "lpfiles")
TEST_LP_DIR = os.path.join(LP_DIR, "test")
DEC_DIR = os.path.join(DATA_DIR, "decfiles")
FEATURE_DIR = os.path.join(DATA_DIR, "featureinf")
BOUNDS_DIR = os.path.join(DATA_DIR, "bounds")
LABELS_PATH = os.path.join(BOUNDS_DIR, "lagrangian_bounds.json")
LP_BOUNDS_PATH = os.path.join(BOUNDS_DIR, "lp_bounds.json")
BOXPLOT_PATH = os.path.join(DATA_DIR, "training_plots", "test_set_boxplots.png")

# Model architecture
FEATURE_EMBEDDING_SIZE = config['model_architecture']['feature_embedding_size']
ENCODER_MLP_DIMS       = config['model_architecture']['encoder_mlp_dims']
GNN_MLP_DIMS           = config['model_architecture']['gnn_mlp_dims']
DECODER_MLP_DIMS       = config['model_architecture']['decoder_mlp_dims']
NUM_MESSAGE_PASSING_LAYERS = config['model_architecture']['num_message_passing_layers']
DROPOUT                = config['model_architecture'].get('dropout', 0.1)

# Function to get batches
def get_batches(files, batch_size):
    return [files[i:i+batch_size] for i in range(0, len(files), batch_size)]

# Custom process_batch for test set
def process_batch_test(batch_files, model, executors, file_to_worker_map, graph_cache, cons_names_cache, device):
    if not batch_files:
        return None, [], []

    # Load graphs
    graph_list = []
    batch_cons_names = []
    for file_name in batch_files:
        json_path = os.path.join(FEATURE_DIR, file_name)
        if file_name in graph_cache:
            graph_data = graph_cache[file_name]
            all_cons_names = cons_names_cache[file_name]
        else:
            graph_data = create_bipartite_graph(json_path)
            with open(json_path, 'r') as f:
                data_dict = json.load(f)
            all_cons_names = list(data_dict.get("constraints", {}).keys())
            graph_cache[file_name] = graph_data
            cons_names_cache[file_name] = all_cons_names

        graph_list.append(graph_data)
        batch_cons_names.append(all_cons_names)

    batch_data = Batch.from_data_list(graph_list).pin_memory().to(device, non_blocking=True)
    lambda_raw_batch, mask_batch, eq_flags_batch = model(batch_data)

    batch_sizes = []
    worker_args_list = []

    for i, file_name in enumerate(batch_files):
        stem = file_name.replace(".json", "")
        lp_path = os.path.join(TEST_LP_DIR, stem + ".lp")
        dec_path = os.path.join(DEC_DIR, stem + ".dec")

        instance_mask = graph_list[i]['constraint'].x[:, 2].bool().tolist()
        all_cons_names = batch_cons_names[i]
        dualized_cons_names = [name for j, name in enumerate(all_cons_names) if instance_mask[j]]
        
        batch_sizes.append(len(dualized_cons_names))
        worker_args_list.append((file_name, lp_path, dec_path, dualized_cons_names))

    current_mip_gap = 0.0 # Strict bound computation for evaluation

    loss, bounds, solve_times = BatchedSubgradientLoss.apply(
        lambda_raw_batch, eq_flags_batch, batch_sizes,
        worker_args_list, executors, file_to_worker_map, current_mip_gap
    )
    return loss, batch_files, bounds, solve_times

def main():
    os.makedirs(os.path.dirname(BOXPLOT_PATH), exist_ok=True)

    if not os.path.exists(TEST_LP_DIR):
        print(f"Test LP directory not found at {TEST_LP_DIR}")
        return

    # Ensure feature JSONs exist for the test set
    print("Ensuring feature files exist...")
    ensure_feature_jsons(TEST_LP_DIR, "Test")

    test_files_lp = sorted([f for f in os.listdir(TEST_LP_DIR) if f.endswith(".lp")])
    test_files_json = [f.replace(".lp", ".json") for f in test_files_lp]

    labels_dict = {}
    if os.path.exists(LABELS_PATH):
        with open(LABELS_PATH, 'r') as f:
            labels_dict = json.load(f)
    else:
        print(f"Warning: Labels file not found at {LABELS_PATH}.")
            
    lp_bounds_dict = {}
    if os.path.exists(LP_BOUNDS_PATH):
        with open(LP_BOUNDS_PATH, 'r') as f:
            lp_bounds_dict = json.load(f)
    else:
        print(f"Warning: LP bounds file not found at {LP_BOUNDS_PATH}.")
            
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = LagrangianMultiplierModel(
        feature_embedding_size=FEATURE_EMBEDDING_SIZE,
        encoder_mlp_dims=ENCODER_MLP_DIMS,
        gnn_mlp_dims=GNN_MLP_DIMS,
        num_message_passing_layers=NUM_MESSAGE_PASSING_LAYERS,
        decoder_mlp_dims=DECODER_MLP_DIMS,
        dropout=DROPOUT
    ).to(device)

    if os.path.exists(WEIGHTS_PATH):
        model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
        print(f"Loaded weights from {WEIGHTS_PATH}")
    else:
        print(f"Weights not found at {WEIGHTS_PATH}")
        return

    model.eval()

    executors = []
    # No caching logic needed for simple evaluation
    executors.append(ProcessPoolExecutor(
        max_workers=NUM_CORES, initializer=worker_init, initargs=(False, 0)
    ))
    
    file_to_worker_map = {}
    for f in test_files_json:
        file_to_worker_map[f] = 0

    graph_cache = {}
    cons_names_cache = {}

    all_test_gaps = []
    all_test_rel_closes = []

    print(f"Evaluating {len(test_files_json)} test instances...")
    
    with torch.no_grad():
        for batch_files in get_batches(test_files_json, BATCH_SIZE):
            sum_loss, actual_files, bounds, solve_times = process_batch_test(
                batch_files, model, executors, file_to_worker_map,
                graph_cache, cons_names_cache, device
            )
            
            if sum_loss is not None:
                gap_sum, gap_count, rel_close_sum, gap_list, rel_close_list = compute_batch_gap_closed(
                    actual_files, bounds, labels_dict, lp_bounds_dict
                )
                all_test_gaps.extend(gap_list)
                all_test_rel_closes.extend(rel_close_list)

    for exc in executors:
        exc.shutdown(wait=True)

    if all_test_gaps and all_test_rel_closes:
        fig, (ax_gap, ax_rel) = plt.subplots(1, 2, figsize=(12, 6))
        
        ax_gap.boxplot(all_test_gaps, showmeans=True)
        gap_mean, gap_median, gap_std = np.mean(all_test_gaps), np.median(all_test_gaps), np.std(all_test_gaps)
        ax_gap.set_title(f"Test Set: Gap LP to LD Bound closed percentage\nMean: {gap_mean:.3f}%, Median: {gap_median:.3f}%")
        ax_gap.set_ylabel("Gap LP to LD Bound closed percentage")
        ax_gap.set_xticks([])
        
        ax_rel.boxplot(all_test_rel_closes, showmeans=True)
        rel_mean, rel_median, rel_std = np.mean(all_test_rel_closes), np.median(all_test_rel_closes), np.std(all_test_rel_closes)
        ax_rel.set_title(f"Test Set: Relative Gap LR to LD Bound\nMean: {rel_mean:.3f}%, Median: {rel_median:.3f}%")
        ax_rel.set_ylabel("Relative Gap LR to LD Bound (%)")
        ax_rel.set_xticks([])
        
        plt.tight_layout()
        plt.savefig(BOXPLOT_PATH)
        plt.close()
        print(f"Saved boxplots to {BOXPLOT_PATH}")
        print(f"Gap LP to LD Bound closed percentage: Mean={gap_mean:.3f}%, Median={gap_median:.3f}%, Std={gap_std:.3f}%")
        print(f"Relative Gap LR to LD Bound: Mean={rel_mean:.3f}%, Median={rel_median:.3f}%, Std={rel_std:.3f}%")
    else:
        print("No gaps/closeness computed. Check if labels exist and if bounds were retrieved correctly.")

if __name__ == '__main__':
    main()
