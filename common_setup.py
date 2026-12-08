
# common_setup.py -- shared by ALL members

import os
import pandas as pd
import networkx as nx

SEED = 42

# ---- 1. Find the folder containing this file ----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---- 2. Load raw data ----
EDGE_PATH = os.path.join(BASE_DIR, "email-Eu-core.txt.gz")
LABEL_PATH = os.path.join(BASE_DIR, "email-Eu-core-department-labels.txt.gz")

# Check that the files exist
if not os.path.exists(EDGE_PATH):
    raise FileNotFoundError(f"Edges file not found: {EDGE_PATH}")

if not os.path.exists(LABEL_PATH):
    raise FileNotFoundError(f"Labels file not found: {LABEL_PATH}")

edges = pd.read_csv(
    EDGE_PATH,
    sep=r"\s+",
    header=None,
    names=["src", "dst"]
)

labels = pd.read_csv(
    LABEL_PATH,
    sep=r"\s+",
    header=None,
    names=["node", "dept"]
)

# ---- 3. Raw directed graph ----
G_raw = nx.from_pandas_edgelist(
    edges, "src", "dst", create_using=nx.DiGraph()
)

# ---- 4. Cleaned directed graph ----
G = G_raw.copy()
G.remove_edges_from(list(nx.selfloop_edges(G)))

# ---- 5. Undirected graph ----
G_u = G.to_undirected()

# ---- 6. Department attributes ----
dept = dict(zip(labels["node"], labels["dept"]))

nx.set_node_attributes(G, dept, "dept")
nx.set_node_attributes(G_u, dept, "dept")

# ---- 7. Summary ----
if __name__ == "__main__":
    print("Raw nodes / edges:", G_raw.number_of_nodes(), G_raw.number_of_edges())
    print("Self loops removed:", nx.number_of_selfloops(G_raw))
    print("G (directed):", G.number_of_nodes(), G.number_of_edges())
    print("G_u (undirected):", G_u.number_of_nodes(), G_u.number_of_edges())
    print("Isolated nodes:", nx.number_of_isolates(G_u))
    print("Departments:", labels["dept"].nunique())
