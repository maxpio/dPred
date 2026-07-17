"""
Generates a GCG (Generic Column Generation) decomposition file (.dec) from an input LP file.
Identifies constraints containing the keyword "hard" (case-insensitive) for the master problem,
while assigning other constraints to separate blocks for decomposition.
"""
import re
import os
import sys
import glob
import yaml

def read_config():
    """Reads configuration from YAML files."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config = {}
    for conf_file in ["config/config_general.yaml", "config/config_data.yaml"]:
        config_path = os.path.join(script_dir, "..", conf_file)
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                config.update(yaml.safe_load(f))
    return config


def generate_dec_file(lp_file, dec_file):
    """
    Reads an .lp file, filters constraints containing 'hard' (case-insensitive)
    into the master problem, and puts every other constraint into its own separate block.
    """
    if not os.path.exists(lp_file):
        print(f"Error: The input file '{lp_file}' does not exist.")
        sys.exit(1)

    master_conss = []
    block_conss = []
    in_constraints_section = False
    
    # Keywords for the CPLEX LP parser
    start_keywords = ["SUBJECT TO", "S.T.", "ST"]
    end_keywords = ["BOUNDS", "BINARIES", "GENERALS", "INTEGERS", "END"]

    print(f"Reading {lp_file}...")
    
    with open(lp_file, 'r') as f:
        for line in f:
            line_upper = line.strip().upper()
            
            # Check if we are entering the constraints section
            if any(line_upper.startswith(kw) for kw in start_keywords):
                in_constraints_section = True
                continue
            # Check if we are leaving the constraints section
            elif any(line_upper.startswith(kw) for kw in end_keywords):
                in_constraints_section = False
                continue
            
            if in_constraints_section:
                # Regex searches for the constraint name before the colon
                match = re.match(r"^\s*([^:\s]+)\s*:", line)
                if match:
                    cons_name = match.group(1)
                    
                    # Logic: Anything with "hard" goes into the master problem
                    if "hard" in cons_name.lower():
                        master_conss.append(cons_name)
                    else:
                        block_conss.append(cons_name)

    if not master_conss and not block_conss:
        print("Warning: No constraints found. Is the .lp file formatted correctly?")
        return

    print(f"Writing {dec_file}...")
    # Ensure the output directory exists
    os.makedirs(os.path.dirname(dec_file), exist_ok=True)
    with open(dec_file, 'w') as f:
        # Header required by GCG
        f.write("PRESOLVED\n0\n")
        
        # NBLOCKS corresponds to the number of block constraints
        f.write(f"NBLOCKS\n{len(block_conss)}\n")
        
        # Write each non-master constraint into its own separate block
        for i, c in enumerate(block_conss, start=1):
            f.write(f"BLOCK {i}\n")
            f.write(f"{c}\n")
            
        # Write Master constraints (Linking constraints)
        f.write("MASTERCONSS\n")
        for c in master_conss:
            f.write(f"{c}\n")
            
    print("\n--- Summary ---")
    print(f"Master Constraints ('hard'): {len(master_conss)}")
    print(f"Block Constraints (others):  {len(block_conss)}")
    print(f"Total Constraints:           {len(master_conss) + len(block_conss)}")
    print(f"Successfully generated:      {dec_file}")

def main():
    """Executes the decomposition file generation for all .lp files in the data directory."""
    config = read_config()
    try:
        data_dir = config["general_settings"]["data_dir"]
    except KeyError:
        raise ValueError("general_settings -> data_dir is not defined in config.yaml")

    lpfiles_dir = os.path.join(data_dir, "lpfiles")
    decfiles_dir = os.path.join(data_dir, "decfiles")

    if not os.path.isdir(lpfiles_dir):
        print(f"Error: lpfiles directory not found at {lpfiles_dir}")
        sys.exit(1)

    # Ensure decfiles directory exists
    os.makedirs(decfiles_dir, exist_ok=True)

    # Find all .lp files in lpfiles_dir (non-recursive)
    lp_files = glob.glob(os.path.join(lpfiles_dir, "*.lp"))
    if not lp_files:
        print(f"No .lp files found in {lpfiles_dir}")
        return
        
    print(f"Found {len(lp_files)} .lp files. Generating .dec files...")
    for lp_file in lp_files:
        if not os.path.isfile(lp_file):
            continue
            
        filename = os.path.basename(lp_file)
        dec_filename = os.path.splitext(filename)[0] + ".dec"
        dec_file = os.path.join(decfiles_dir, dec_filename)
        
        generate_dec_file(lp_file, dec_file)
        
    print("All .dec files generated successfully!")

if __name__ == "__main__":
    main()