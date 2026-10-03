import os
import random
import yaml

# ==========================================
# CONSTANTS: DIRECTORY PATHS
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CONFIG_PATH = os.path.join(BASE_DIR, "..", "config", "config_general.yaml")
with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)
DATA_DIR = config["general_settings"]["data_dir"]

INPUT_DIR = os.path.join(BASE_DIR, "..", "data_raw", "GAPD") # Retained for your project structure
OUTPUT_DIR = os.path.join(DATA_DIR, "lpfiles")
DEC_DIR = os.path.join(DATA_DIR, "decfiles")

# ==========================================
# CONSTANTS: TYPE D GENERATION PARAMETERS
# ==========================================
NUM_INSTANCES = 2000    # How many instances to generate
NUM_AGENTS = 20      # Number of agents (m)
NUM_JOBS = 200       # Number of jobs (n)
BASE_FILENAME = "gapdcstm"
SEED = 47            # Random seed for reproducibility
# ==========================================

def generate_type_d_data(m, n):
    """
    Generates cost, resource, and capacity data using the Chu & Beasley 
    Type D inverse-correlation formulas.
    """
    costs = []
    resources = []
    capacities = []

    for i in range(m):
        agent_costs = []
        agent_resources = []
        
        for j in range(n):
            # Resource consumed: Random integer between 1 and 100
            r_ij = random.randint(1, 100)
            
            # Noise variable: Random integer between -10 and 10
            e = random.randint(-10, 10)
            
            # Cost formula: 111 - resource + noise
            c_ij = 111 - r_ij + e
            
            agent_resources.append(r_ij)
            agent_costs.append(c_ij)
            
        costs.append(agent_costs)
        resources.append(agent_resources)
        
        # Capacity formula: 80% of the sum of resources / number of agents
        # We cast to int to keep the standard integer formatting of GAP
        b_i = int((0.8 * sum(agent_resources)) / m)
        capacities.append(b_i)

    return costs, resources, capacities

def write_lp_file(filepath, m, n, costs, resources, capacities, prob_name):
    """
    Writes the generated data into CPLEX LP format.
    Variables: x_i_j (1 if agent i is assigned to job j, 0 otherwise)
    """
    with open(filepath, 'w') as f:
        f.write(f"\\ Problem: {prob_name}\n")
        f.write("Minimize\n")
        f.write(" obj:\n")
        
        # Objective Function: Minimize total cost
        for i in range(m):
            for j in range(n):
                if costs[i][j] >= 0:
                    f.write(f" + {costs[i][j]} x_{i}_{j}\n")
                else:
                    f.write(f" - {abs(costs[i][j])} x_{i}_{j}\n")
                    
        f.write("Subject To\n")
        
        # Constraint 1: Each job j must be assigned to exactly one agent
        for j in range(n):
            f.write(f" hard_job_{j}:\n")
            for i in range(m):
                f.write(f" + 1 x_{i}_{j}\n")
            f.write(" = 1\n")
            
        # Constraint 2: Agent i cannot exceed their capacity
        for i in range(m):
            f.write(f" cap_{i}:\n")
            for j in range(n):
                f.write(f" + {resources[i][j]} x_{i}_{j}\n")
            f.write(f" <= {capacities[i]}\n")
            
        # Define variable bounds/types
        f.write("Binary\n")
        for i in range(m):
            for j in range(n):
                f.write(f" x_{i}_{j}\n")
                
        f.write("End\n")

def write_dec_file(filepath, m, n):
    """
    Writes the decomposition (.dec) file for GCG.
    m: number of agents (blocks)
    n: number of jobs (master constraints)
    """
    with open(filepath, 'w') as f:
        f.write("PRESOLVED\n0\n")
        f.write("NBLOCKS\n")
        f.write(f"{m}\n")
        
        # Write Blocks (1 per agent)
        for i in range(m):
            f.write(f"BLOCK {i+1}\n")
            f.write(f"cap_{i}\n")
            
        # Write Master Constraints
        f.write("MASTERCONSS\n")
        for j in range(n):
            f.write(f"hard_job_{j}\n")

def main():
    # Ensure output directories exist
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(DEC_DIR, exist_ok=True)
    
    random.seed(SEED)
    
    print(f"Generating {NUM_INSTANCES} Type D instances...")
    print(f"Size: {NUM_AGENTS} agents, {NUM_JOBS} jobs.\n")
    
    for p in range(NUM_INSTANCES):
        # Generate the math
        costs, resources, capacities = generate_type_d_data(NUM_AGENTS, NUM_JOBS)
        
        # File paths
        if NUM_INSTANCES == 1:
            prob_name = "test"
        else:
            prob_name = f"{BASE_FILENAME}_{NUM_AGENTS}_{NUM_JOBS}_{p+1}"
            
        out_path_lp = os.path.join(OUTPUT_DIR, f"{prob_name}.lp")
        out_path_dec = os.path.join(DEC_DIR, f"{prob_name}.dec")
        
        # Write to disk
        write_lp_file(out_path_lp, NUM_AGENTS, NUM_JOBS, costs, resources, capacities, prob_name)
        write_dec_file(out_path_dec, NUM_AGENTS, NUM_JOBS)
        
        print(f"Generated: {prob_name}.lp and .dec")
        
    print(f"\nSuccessfully generated {NUM_INSTANCES} instances in '{OUTPUT_DIR}' and '{DEC_DIR}'.")

if __name__ == "__main__":
    main()