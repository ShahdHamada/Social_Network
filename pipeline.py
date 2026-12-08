"""
pipeline.py  --  data loading, feature engineering and model training.

This file mirrors the team notebook (Social_Network_Project_Final_Fixed.ipynb)
so the app reproduces the same numbers:

  * same graph construction as common_setup.py  (G_raw -> G -> G_u, SEED = 42)
  * 80/20 split of the positive edges, test edges removed BEFORE network features
  * negative pairs sampled from the non-edges of G_u (1 : 1)
  * training features built with the 5-fold "remove the fold's edges first" scheme
  * Logistic Regression vs Random Forest chosen on a validation split (best F1)
  * the same chosen model trained Before SNA (same_department) and After SNA (16 features)
"""
from pathlib import Path

import joblib
import networkx as nx
import numpy as np
import pandas as pd
from networkx.algorithms import community as nx_comm
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CACHE_FILE = BASE_DIR / "cache" / "artifacts.joblib"

# Column order is identical to the notebook (X_train_ml)
FEATURE_COLS = [
    "same_department", "common_neighbors", "jaccard", "adamic_adar",
    "preferential_attachment", "degree_u", "degree_v", "pagerank_u",
    "pagerank_v", "clustering_u", "clustering_v", "betweenness_u",
    "betweenness_v", "closeness_u", "closeness_v", "same_community",
]

FEATURE_MEANING = {
    "same_department": "Both people are in the same department (non-network)",
    "common_neighbors": "Number of shared contacts",
    "jaccard": "Overlap between the two contact lists",
    "adamic_adar": "Shared contacts, rare contacts count more",
    "preferential_attachment": "Degree(u) x Degree(v)  (popular hubs)",
    "degree_u": "Number of contacts of person u",
    "degree_v": "Number of contacts of person v",
    "pagerank_u": "PageRank of person u",
    "pagerank_v": "PageRank of person v",
    "clustering_u": "How interconnected u's contacts are",
    "clustering_v": "How interconnected v's contacts are",
    "betweenness_u": "How often u is a bridge on shortest paths",
    "betweenness_v": "How often v is a bridge on shortest paths",
    "closeness_u": "How close u is to everybody else",
    "closeness_v": "How close v is to everybody else",
    "same_community": "Both in the same Louvain community",
}

FEATURE_GROUPS = {
    "Shared neighbours (Common Neighbors, Jaccard, Adamic-Adar)":
        ["common_neighbors", "jaccard", "adamic_adar"],
    "Popular hubs (Degree, Preferential Attachment, PageRank)":
        ["preferential_attachment", "degree_u", "degree_v", "pagerank_u", "pagerank_v"],
    "Brokers / reach (Betweenness, Closeness)":
        ["betweenness_u", "betweenness_v", "closeness_u", "closeness_v"],
    "Local cohesion (Clustering coefficient)": ["clustering_u", "clustering_v"],
    "Same detected community": ["same_community"],
    "Same department (non-network)": ["same_department"],
}


# --------------------------------------------------------------------------
# 1. Data
# --------------------------------------------------------------------------
def _find(name):
    for folder in (DATA_DIR, BASE_DIR):
        for suffix in ("", ".gz"):
            p = folder / (name + suffix)
            if p.exists():
                return p
    raise FileNotFoundError(f"Could not find {name}(.gz) in {DATA_DIR}")


def load_graphs():
    """Same objects as common_setup.py: edges, labels, G_raw, G, G_u, dept."""
    edges = pd.read_csv(_find("email-Eu-core.txt"), sep=r"\s+", header=None,
                        names=["src", "dst"])
    labels = pd.read_csv(_find("email-Eu-core-department-labels.txt"), sep=r"\s+",
                         header=None, names=["node", "dept"])
    G_raw = nx.from_pandas_edgelist(edges, "src", "dst", create_using=nx.DiGraph())
    G = G_raw.copy()
    G.remove_edges_from(list(nx.selfloop_edges(G)))
    G_u = G.to_undirected()
    dept = dict(zip(labels["node"], labels["dept"]))
    nx.set_node_attributes(G, dept, "dept")
    nx.set_node_attributes(G_u, dept, "dept")
    return edges, labels, G_raw, G, G_u, dept


# --------------------------------------------------------------------------
# 2. Features (copied from the notebook)
# --------------------------------------------------------------------------
def build_graph_features(graph):
    communities = nx.community.louvain_communities(graph, seed=SEED)
    return {
        "degree": dict(graph.degree()),
        "pagerank": nx.pagerank(graph),
        "clustering": nx.clustering(graph),
        "betweenness": nx.betweenness_centrality(graph),
        "closeness": nx.closeness_centrality(graph),
        "community_id": {n: cid for cid, c in enumerate(communities) for n in c},
    }


def extract_features(u, v, graph, stats, dept):
    nu, nv = set(graph.neighbors(u)), set(graph.neighbors(v))
    common, union = nu & nv, nu | nv
    adamic_adar = sum(1 / np.log(graph.degree(w)) for w in common if graph.degree(w) > 1)
    d = stats["degree"]
    return {
        "same_department": int(dept[u] == dept[v]),
        "common_neighbors": len(common),
        "jaccard": len(common) / len(union) if union else 0,
        "adamic_adar": adamic_adar,
        "preferential_attachment": d[u] * d[v],
        "degree_u": d[u], "degree_v": d[v],
        "pagerank_u": stats["pagerank"][u], "pagerank_v": stats["pagerank"][v],
        "clustering_u": stats["clustering"][u], "clustering_v": stats["clustering"][v],
        "betweenness_u": stats["betweenness"][u], "betweenness_v": stats["betweenness"][v],
        "closeness_u": stats["closeness"][u], "closeness_v": stats["closeness"][v],
        "same_community": int(stats["community_id"][u] == stats["community_id"][v]),
    }


def _metrics(y, pred, prob):
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1-Score": f1_score(y, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y, prob),
    }


# --------------------------------------------------------------------------
# 3. Build everything once and cache it
# --------------------------------------------------------------------------
def build_artifacts(progress=None):
    def say(frac, msg):
        if progress:
            progress(min(frac, 1.0), msg)

    say(0.02, "Loading data and building the graphs...")
    edges, labels, G_raw, G, G_u, dept = load_graphs()

    # ---- split + leakage-safe training graph ----
    all_edges = list(G_u.edges())
    train_edges, test_edges = train_test_split(all_edges, test_size=0.2, random_state=SEED)
    G_train = G_u.copy()
    G_train.remove_edges_from(test_edges)

    say(0.05, "Sampling negative pairs...")
    neg = pd.DataFrame(list(nx.non_edges(G_u)), columns=["u", "v"]).sample(
        n=len(all_edges), random_state=SEED)
    negative_edges = list(neg.itertuples(index=False, name=None))
    negative_train, negative_test = train_test_split(
        negative_edges, test_size=0.2, random_state=SEED)

    # ---- training features: 5 folds, each fold's positive edges removed first ----
    n_folds = 5
    pos_folds = np.array_split(np.array(train_edges, dtype=int), n_folds)
    neg_folds = np.array_split(np.array(negative_train, dtype=int), n_folds)
    tr_pos, tr_neg = [], []
    for i, (pf, nf) in enumerate(zip(pos_folds, neg_folds)):
        say(0.08 + 0.55 * i / n_folds, f"Training features: fold {i + 1} of {n_folds} "
            "(centralities + communities on the fold graph)...")
        G_fold = G_train.copy()
        G_fold.remove_edges_from([tuple(e) for e in pf])
        fs = build_graph_features(G_fold)
        tr_pos += [extract_features(u, v, G_fold, fs, dept) for u, v in pf]
        tr_neg += [extract_features(u, v, G_fold, fs, dept) for u, v in nf]

    say(0.66, "Test features (computed on the training graph only)...")
    stats = build_graph_features(G_train)
    te_pos = [extract_features(u, v, G_train, stats, dept) for u, v in test_edges]
    te_neg = [extract_features(u, v, G_train, stats, dept) for u, v in negative_test]

    X_train = pd.concat([pd.DataFrame(tr_pos), pd.DataFrame(tr_neg)], ignore_index=True)[FEATURE_COLS]
    X_test = pd.concat([pd.DataFrame(te_pos), pd.DataFrame(te_neg)], ignore_index=True)[FEATURE_COLS]
    y_train = np.array([1] * len(tr_pos) + [0] * len(tr_neg))
    y_test = np.array([1] * len(te_pos) + [0] * len(te_neg))

    # ---- model comparison on a validation split (test set untouched) ----
    say(0.72, "Comparing Logistic Regression and Random Forest...")
    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=SEED))]),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
    }
    Xa, Xv, ya, yv = train_test_split(X_train, y_train, test_size=0.20,
                                      random_state=SEED, stratify=y_train)
    val_rows = []
    for name, est in models.items():
        m = clone(est).fit(Xa, ya)
        val_rows.append({"Model": name, **_metrics(yv, m.predict(Xv), m.predict_proba(Xv)[:, 1])})
    val_df = pd.DataFrame(val_rows)
    best_name = val_df.loc[val_df["F1-Score"].idxmax(), "Model"]

    # ---- Before / After SNA with the SAME model and SAME split ----
    say(0.80, f"Training {best_name} (Before SNA and After SNA)...")
    model_before = clone(models[best_name]).fit(X_train[["same_department"]], y_train)
    model_after = clone(models[best_name]).fit(X_train, y_train)

    pb = model_before.predict_proba(X_test[["same_department"]])[:, 1]
    pa = model_after.predict_proba(X_test)[:, 1]
    yb, ya_ = (pb >= 0.5).astype(int), (pa >= 0.5).astype(int)
    results = pd.DataFrame({"Before SNA": _metrics(y_test, yb, pb),
                            "After SNA": _metrics(y_test, ya_, pa)})
    results["Difference (pp)"] = (results["After SNA"] - results["Before SNA"]) * 100
    roc = {}
    for key, p in (("Before SNA", pb), ("After SNA", pa)):
        fpr, tpr, _ = roc_curve(y_test, p)
        roc[key] = (fpr, tpr)
    cms = {"Before SNA": confusion_matrix(y_test, yb, labels=[0, 1]),
           "After SNA": confusion_matrix(y_test, ya_, labels=[0, 1])}

    # ---- importance (single features + grouped) ----
    say(0.88, "Permutation importance...")
    perm = permutation_importance(model_after, X_test, y_test, scoring="f1",
                                  n_repeats=10, random_state=SEED, n_jobs=-1)
    feat_imp = pd.DataFrame({"Feature": X_test.columns,
                             "Mean F1 decrease": perm.importances_mean,
                             "Std": perm.importances_std}
                            ).sort_values("Mean F1 decrease", ascending=False).reset_index(drop=True)
    rng = np.random.RandomState(SEED)
    base_f1 = f1_score(y_test, model_after.predict(X_test))
    rows = []
    for g, cols in FEATURE_GROUPS.items():
        drops = []
        for _ in range(10):
            Xp = X_test.copy()
            Xp[cols] = X_test[cols].to_numpy()[rng.permutation(len(Xp))]
            drops.append(base_f1 - f1_score(y_test, model_after.predict(Xp)))
        rows.append({"Relationship type": g, "Mean F1 drop": np.mean(drops), "Std": np.std(drops)})
    group_imp = pd.DataFrame(rows).sort_values("Mean F1 drop", ascending=False).reset_index(drop=True)

    # ---- node table for the explorer (full graph, Part A style) ----
    say(0.94, "Centralities for the dataset explorer...")
    parts = nx_comm.louvain_communities(G_u, weight=None, resolution=1, seed=SEED)
    parts = sorted([set(p) for p in parts], key=lambda c: (-len(c), min(c)))
    comm_of = {n: cid for cid, c in enumerate(parts) for n in c}
    modularity = nx_comm.modularity(G_u, parts)
    node_table = pd.DataFrame({
        "node": sorted(G_u.nodes()),
    })
    node_table["department"] = node_table["node"].map(dept)
    node_table["community"] = node_table["node"].map(comm_of)
    node_table["degree"] = node_table["node"].map(dict(G_u.degree()))
    node_table["degree_centrality"] = node_table["node"].map(nx.degree_centrality(G_u))
    node_table["betweenness"] = node_table["node"].map(nx.betweenness_centrality(G_u))
    node_table["closeness"] = node_table["node"].map(nx.closeness_centrality(G_u))
    node_table["pagerank"] = node_table["node"].map(nx.pagerank(G))   # directed graph, as in Part A
    node_table["clustering"] = node_table["node"].map(nx.clustering(G_u))

    degs = np.array([d for _, d in G_u.degree()])
    same_dept_edges = sum(1 for u, v in G_u.edges() if dept[u] == dept[v])
    summary = {
        "nodes": G_u.number_of_nodes(),
        "edges_undirected": G_u.number_of_edges(),
        "edges_directed": G.number_of_edges(),
        "edges_raw": G_raw.number_of_edges(),
        "self_loops": nx.number_of_selfloops(G_raw),
        "isolated": nx.number_of_isolates(G_u),
        "components": nx.number_connected_components(G_u),
        "density": nx.density(G_u),
        "avg_degree": degs.mean(),
        "max_degree": int(degs.max()),
        "departments": labels["dept"].nunique(),
        "communities_total": len(parts),
        "communities_multi": sum(1 for c in parts if len(c) > 1),
        "modularity": modularity,
        "same_dept_edge_share": same_dept_edges / G_u.number_of_edges(),
        "train_edges": len(train_edges), "test_edges": len(test_edges),
        "train_pairs": len(X_train), "test_pairs": len(X_test),
    }

    art = {
        "G_u": G_u, "G_train": G_train, "dept": dept, "stats": stats,
        "model_before": model_before, "model_after": model_after,
        "best_model_name": best_name, "validation": val_df,
        "results": results, "roc": roc, "confusion": cms,
        "feature_importance": feat_imp, "group_importance": group_imp,
        "class_medians": pd.DataFrame({
            "Linked (median)": X_train[y_train == 1].median(),
            "Not linked (median)": X_train[y_train == 0].median()}),
        "node_table": node_table, "partA_communities": comm_of,
        "dept_sizes": labels["dept"].value_counts().sort_index(),
        "degree_values": degs, "summary": summary,
        "test_edges": [tuple(map(int, e)) for e in test_edges],
        "negative_test": [tuple(map(int, e)) for e in negative_test],
    }
    say(0.98, "Saving cache...")
    CACHE_FILE.parent.mkdir(exist_ok=True)
    joblib.dump(art, CACHE_FILE, compress=3)
    say(1.0, "Done.")
    return art


def load_artifacts():
    return joblib.load(CACHE_FILE)


# --------------------------------------------------------------------------
# 4. Scoring helpers used by the app
#    The model only ever sees the TRAINING graph (80 % of the edges). The full
#    graph G_u is used only to show the ground truth.
# --------------------------------------------------------------------------
def pair_features(A, u, v):
    G_train, stats, dept = A["G_train"], A["stats"], A["dept"]
    if G_train.has_edge(u, v):
        # this link was in the training graph: hide it, exactly as was done for the training folds
        H = G_train.copy()
        H.remove_edge(u, v)
        s = dict(stats)
        s["degree"] = {**stats["degree"], u: stats["degree"][u] - 1, v: stats["degree"][v] - 1}
        return extract_features(u, v, H, s, dept)
    return extract_features(u, v, G_train, stats, dept)


def predict_pair(A, u, v):
    row = pd.DataFrame([pair_features(A, u, v)])[FEATURE_COLS]
    p_after = float(A["model_after"].predict_proba(row)[0, 1])
    p_before = float(A["model_before"].predict_proba(row[["same_department"]])[0, 1])
    return row.iloc[0], p_before, p_after


def recommend(A, u, k=10):
    G_train, G_u, dept = A["G_train"], A["G_u"], A["dept"]
    known = set(G_train.neighbors(u)) | {u}
    cands = [n for n in G_u.nodes() if n not in known]
    X = pd.DataFrame([extract_features(u, v, G_train, A["stats"], dept) for v in cands])[FEATURE_COLS]
    prob = A["model_after"].predict_proba(X)[:, 1]
    out = pd.DataFrame({
        "person": cands,
        "department": [dept[v] for v in cands],
        "probability": prob,
        "shared_contacts": X["common_neighbors"].values,
        "same_department": X["same_department"].values.astype(bool),
        "same_community": X["same_community"].values.astype(bool),
        "real_link_in_dataset": [G_u.has_edge(u, v) for v in cands],
    })
    return out.sort_values("probability", ascending=False).head(k).reset_index(drop=True)
