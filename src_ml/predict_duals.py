"""
Standalone script to extract features and predict dual values for a batch of instances.
"""
import os
import sys
import time
import yaml
import argparse
import torch
from pathlib import Path
from torch_geometric.data import Batch
from concurrent.futures import ProcessPoolExecutor, as_completed
import collections.abc

# Resolve paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CURRENT_DIR)
sys.path.append(BASE_DIR)

from src_ml.input_graph import create_bipartite_graph_from_dict
from src_ml.model import LagrangianMultiplierModel
from src_ml.feature_extractor import extract_features_single

def deep_update(d, u):
    if not u: return d
    for k, v in u.items():
        if isinstance(v, collections.abc.Mapping):
            d[k] = deep_update(d.get(k, {}), v)
        else:
            d[k] = v
    return d

config = {}
for conf_file in ["config/config_general.yaml", "config/config_ml.yaml", "config/config_test_base.yaml"]:
    path = os.path.join(BASE_DIR, conf_file)
    if os.path.exists(path):
        with open(path, 'r') as f:
            deep_update(config, yaml.safe_load(f) or {})

exp_config = os.environ.get("EXPERIMENT_CONFIG")
if exp_config and os.path.exists(exp_config):
    with open(exp_config, 'r') as f:
        deep_update(config, yaml.safe_load(f) or {})

# Model architecture
FEATURE_EMBEDDING_SIZE = config['model_architecture']['feature_embedding_size']
ENCODER_MLP_DIMS = config['model_architecture']['encoder_mlp_dims']
GNN_MLP_DIMS = config['model_architecture']['gnn_mlp_dims']
DECODER_MLP_DIMS = config['model_architecture']['decoder_mlp_dims']
NUM_MESSAGE_PASSING_LAYERS = config['model_architecture']['num_message_passing_layers']
DROPOUT = config['model_architecture'].get('dropout', 0.0)

data_dir = Path(config['general_settings']['data_dir']).resolve()
DEFAULT_WEIGHTS_PATH = data_dir / "weights" / config['general_settings'].get('weights_filename', 'gaptest.pth')

def _extract_wrapper(args_tuple):
    lp_path, dec_path = args_tuple
    maxrounds = config['feature_extraction'].get('presolving_maxrounds', 0)
    return extract_features_single(str(lp_path), str(dec_path), maxrounds=maxrounds, quiet=True, extract_lp_bound=False)

def predict_duals(feature_dict: dict, weights_path: str, quiet: bool = False) -> tuple[dict, str]:
    if not quiet:
        print(f"Predicting dual values with ML model ({weights_path})")
    start = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    graph_data = create_bipartite_graph_from_dict(feature_dict).to(device)
    model = LagrangianMultiplierModel(
        feature_embedding_size=FEATURE_EMBEDDING_SIZE,
        encoder_mlp_dims=ENCODER_MLP_DIMS,
        gnn_mlp_dims=GNN_MLP_DIMS,
        num_message_passing_layers=NUM_MESSAGE_PASSING_LAYERS,
        decoder_mlp_dims=DECODER_MLP_DIMS,
        dropout=DROPOUT
    ).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    all_cons_names = list(feature_dict.get("constraints", {}).keys())
    with torch.no_grad():
        batch_data = Batch.from_data_list([graph_data]).to(device)
        lambda_raw, dualized_mask, eq_flags = model(batch_data)
        actual_multipliers = torch.where(eq_flags > 0.5, lambda_raw, torch.relu(lambda_raw))
    actual_multipliers = actual_multipliers.cpu().tolist()
    mask_list = dualized_mask.cpu().tolist()
    dualized_cons_names = [name for j, name in enumerate(all_cons_names) if mask_list[j]]
    mult_dict = dict(zip(dualized_cons_names, actual_multipliers))
    lines = [f'"{k}": {v},' for k, v in mult_dict.items()]
    dual_txt = "\n".join(lines) + "\n"
    if not quiet:
        print(f"  Predicted {len(mult_dict)} dual multipliers in {time.time() - start:.2f}s")
    return mult_dict, dual_txt

def main():
    parser = argparse.ArgumentParser(description="Extract features and predict duals (batch mode)")
    parser.add_argument("--data-dir", type=Path, default=data_dir, help="Absolute path to the data directory")
    parser.add_argument("--lpfile-subdir", type=str, default=config['prediction_parameters'].get('lpfile_subdir', 'test'))
    parser.add_argument("--dualvalue-type", type=str, default="predicted", help="Directory name to save duals")
    parser.add_argument("--weights", type=Path, default=Path(DEFAULT_WEIGHTS_PATH), help="Path to trained model weights (.pth)")
    parser.add_argument("--num-cores", type=int, default=config['general_settings'].get('num_cores', 1))
    parser.add_argument("--gpu-batch-size", type=int, default=config['general_settings'].get('gpu_batch_size', 16))
    parser.add_argument("--quiet", action="store_true", help="Less verbose output")
    args = parser.parse_args()
    
    data_dir_path = args.data_dir
    lp_dir = data_dir_path / "lpfiles"
    if args.lpfile_subdir:
        lp_dir = lp_dir / args.lpfile_subdir
        
    dec_dir = data_dir_path / "decfiles"
    dual_dir = data_dir_path / "dualvalues" / args.dualvalue_type
    dual_dir.mkdir(parents=True, exist_ok=True)
    
    if not lp_dir.is_dir():
        sys.exit(f"Error: LP directory not found: {lp_dir}")
    if not dec_dir.is_dir():
        sys.exit(f"Error: DEC directory not found: {dec_dir}")
    if not args.weights.exists():
        sys.exit(f"Error: Model weights not found: {args.weights}")

    instance_files = sorted(list(lp_dir.glob("*.lp")))
    only_with_prefix = config.get('prediction_parameters', {}).get('only_with_prefix', "")
    if only_with_prefix:
        instance_files = [f for f in instance_files if f.name.startswith(only_with_prefix)]

    if not instance_files:
        sys.exit(f"Error: No .lp files found in {lp_dir}")

    instance_pairs = []
    for lp_file in instance_files:
        dec_file = dec_dir / f"{lp_file.stem}.dec"
        if not dec_file.exists():
            print(f"  [!] Skipping {lp_file.stem}: no matching .dec file at {dec_file}")
            continue
        instance_pairs.append((lp_file, dec_file))

    n_instances = len(instance_pairs)
    is_batch = n_instances > 1
    num_cores = min(args.num_cores, n_instances) if is_batch else 1

    print("=" * 70)
    print(f"  Dual Prediction Pipeline — {'Batch' if is_batch else 'Single'} Mode")
    print(f"  LP dir:    {lp_dir}")
    print(f"  DEC dir:   {dec_dir}")
    print(f"  Instances: {n_instances} selected from {args.lpfile_subdir} set")
    if is_batch:
        print(f"  Cores:     {num_cores}  |  GPU batch size: {args.gpu_batch_size}")
    print("=" * 70)

    pipeline_start = time.time()

    if not is_batch:
        lp_file, dec_file = instance_pairs[0]
        instance_name = lp_file.stem
        dual_file = dual_dir / f"{instance_name}.txt"
        
        feature_dict = extract_features_single(
            str(lp_file), 
            str(dec_file), 
            maxrounds=config['feature_extraction'].get('presolving_maxrounds', 0),
            quiet=args.quiet,
            extract_lp_bound=False
        )
        mult_dict, dual_txt = predict_duals(feature_dict, str(args.weights), quiet=args.quiet)
        with open(dual_file, 'w') as f:
            f.write(dual_txt)
        if not args.quiet:
            print(f"  Predicted duals saved to: {dual_file}")

    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = LagrangianMultiplierModel(
            feature_embedding_size=FEATURE_EMBEDDING_SIZE,
            encoder_mlp_dims=ENCODER_MLP_DIMS,
            gnn_mlp_dims=GNN_MLP_DIMS,
            num_message_passing_layers=NUM_MESSAGE_PASSING_LAYERS,
            decoder_mlp_dims=DECODER_MLP_DIMS,
            dropout=DROPOUT
        ).to(device)
        model.load_state_dict(torch.load(str(args.weights), map_location=device))
        model.eval()

        batch_size = args.gpu_batch_size
        if device.type == 'cpu':
            batch_size = len(instance_pairs)

        for batch_start in range(0, len(instance_pairs), batch_size):
            batch_end = min(batch_start + batch_size, len(instance_pairs))
            chunk_pairs = instance_pairs[batch_start:batch_end]
            chunk_names = [lp.stem for lp, _ in chunk_pairs]
            n_chunk = len(chunk_pairs)

            print(f"\n{'=' * 50}")
            print(f"  Processing Batch {(batch_start//batch_size) + 1} "
                  f"(Instances {batch_start+1}–{batch_end} / {len(instance_pairs)})")
            print(f"{'=' * 50}")

            print(f"  Phase 1: Extracting features ({num_cores} cores) ...")
            phase1_start = time.time()
            feature_dicts = {}
            with ProcessPoolExecutor(max_workers=num_cores) as pool:
                future_to_name = {
                    pool.submit(_extract_wrapper, pair): pair[0].stem
                    for pair in chunk_pairs
                }
                for future in as_completed(future_to_name):
                    name = future_to_name[future]
                    try:
                        feature_dicts[name] = future.result()
                    except Exception as exc:
                        print(f"    [!] FAILED extraction: {name} — {exc}")

            phase1_elapsed = time.time() - phase1_start
            print(f"    Done in {phase1_elapsed:.2f}s  ({len(feature_dicts)}/{n_chunk} succeeded)")

            print(f"  Phase 2: Predicting duals (GPU) ...")
            phase2_start = time.time()
            
            ordered_names = [n for n in chunk_names if n in feature_dicts]
            graphs = []
            cons_names_per_instance = []
            for name in ordered_names:
                fd_dict = feature_dicts[name]
                graph_data = create_bipartite_graph_from_dict(fd_dict).to(device)
                graphs.append(graph_data)
                cons_names_per_instance.append(list(fd_dict.get("constraints", {}).keys()))

            predicted_count = 0
            if graphs:
                with torch.no_grad():
                    batch_data = Batch.from_data_list(graphs).to(device)
                    lambda_raw, dualized_mask, eq_flags = model(batch_data)
                    actual_multipliers = torch.where(eq_flags > 0.5, lambda_raw, torch.relu(lambda_raw))

                actual_multipliers_cpu = actual_multipliers.cpu()
                mask_cpu = dualized_mask.cpu()
                
                if hasattr(batch_data['constraint'], 'batch') and batch_data['constraint'].batch is not None:
                    cons_batch_indices = batch_data['constraint'].batch.cpu()
                else:
                    cons_batch_indices = torch.zeros(len(mask_cpu), dtype=torch.long)
                    
                dualized_batch_indices = cons_batch_indices[mask_cpu]

                for i, name in enumerate(ordered_names):
                    idx_mask = (cons_batch_indices == i)
                    idx_mask_dual = (dualized_batch_indices == i)
                    
                    inst_mults = actual_multipliers_cpu[idx_mask_dual].tolist()
                    inst_mask = mask_cpu[idx_mask].tolist()
                    all_cons = cons_names_per_instance[i]

                    dualized_names = [cname for j, cname in enumerate(all_cons) if inst_mask[j]]
                    mult_dict = dict(zip(dualized_names, inst_mults))

                    lines = [f'"{k}": {v},' for k, v in mult_dict.items()]
                    dual_txt = "\n".join(lines) + "\n"

                    dual_file = dual_dir / f"{name}.txt"
                    with open(dual_file, 'w') as f:
                        f.write(dual_txt)
                    predicted_count += 1

            phase2_elapsed = time.time() - phase2_start
            print(f"    Done in {phase2_elapsed:.2f}s  ({predicted_count} predicted)")

    pipeline_elapsed = time.time() - pipeline_start
    print(f"\n{'=' * 70}")
    print(f"  Total wall-clock time: {pipeline_elapsed:.2f}s")
    print("=" * 70)

if __name__ == "__main__":
    main()
