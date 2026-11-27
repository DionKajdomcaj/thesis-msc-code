import sys
import os
import json
import csv
import datetime
import logging
import numpy as np
import networkx as nx
import networkx.algorithms.community as nx_comm
from scipy.sparse import save_npz
from scipy.stats import spearmanr, linregress
from sklearn.preprocessing import LabelBinarizer

SET_MLP_PATH = os.path.join(
    os.path.dirname(__file__),
    "SET-MLP-Sparse-Python-Data-Structures"
)
sys.path.insert(0, SET_MLP_PATH)

from set_mlp_sparse_data_structures import SET_MLP, Relu, Sigmoid, MSE


N_RUNS        = 20
EPOCHS        = 100
SNAPSHOT_FREQ = 10
EPSILON       = 20
ZETA          = 0.3
HIDDEN        = 1000
BATCH_SIZE    = 256
LEARNING_RATE = 0.01
MOMENTUM      = 0.9
WEIGHT_DECAY  = 0.0002
RESULTS_DIR   = "results"


def configure_logging():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        stream=sys.stdout,
        force=True,
    )
    return logging.getLogger(__name__)


LOGGER = configure_logging()


def load_fashion_mnist():
    from sklearn.datasets import fetch_openml

    LOGGER.info("Loading Fashion-MNIST from OpenML")
    ds = fetch_openml("Fashion-MNIST", version=1, as_frame=False)
    X = ds.data.reshape(-1, 28, 28)
    y = ds.target.astype(np.int64)
    X_train, X_test = X[:60000], X[60000:]
    y_train, y_test = y[:60000], y[60000:]

    X_train = X_train.reshape(-1, 784).astype(np.float64) / 255.0
    X_test  = X_test.reshape(-1, 784).astype(np.float64) / 255.0

    lb = LabelBinarizer()
    Y_train = lb.fit_transform(y_train).astype(np.float64)
    Y_test  = lb.transform(y_test).astype(np.float64)

    LOGGER.info("Loaded Fashion-MNIST | train=%s test=%s", X_train.shape, X_test.shape)
    return X_train, Y_train, X_test, Y_test


def save_topology_snapshot(model, run_id, epoch):
    path = os.path.join(RESULTS_DIR, f"run{run_id:03d}_epoch{epoch:04d}")
    os.makedirs(path, exist_ok=True)
    for i, layer_id in enumerate(sorted(model.w.keys())):
        W = model.w[layer_id]
        save_npz(os.path.join(path, f"layer{i}.npz"), W.astype(np.float32))
    LOGGER.info("Saved topology snapshot for run=%02d epoch=%03d to %s", run_id, epoch, path)


def build_graph(W_list):
    G = nx.Graph()
    offset = 0
    pre_nodes = set()
    post_nodes = set()
    for W in W_list:
        rows, cols = W.nonzero()
        n_pre = W.shape[0]
        for r, c in zip(rows, cols):
            u = r + offset
            v = c + offset + n_pre
            G.add_edge(u, v)
            pre_nodes.add(u)
            post_nodes.add(v)
        offset += n_pre
    return G, pre_nodes, post_nodes


def project_graph(G, post_nodes):
    post_in_G = post_nodes & set(G.nodes())
    if len(post_in_G) < 2:
        return nx.Graph()
    return nx.bipartite.weighted_projected_graph(G, post_in_G)


def compute_power_law_alpha(degrees):
    vals, counts = np.unique(degrees, return_counts=True)
    vals = vals[vals > 0]
    counts = counts[len(counts) - len(vals):]
    if len(vals) < 3:
        return float("nan"), 0.0
    log_k = np.log10(vals.astype(float))
    log_p = np.log10(counts.astype(float) / counts.sum())
    slope, _, r_value, _, _ = linregress(log_k, log_p)
    return float(-slope), float(r_value ** 2)


def compute_small_world_sigma(G_proj, clustering):
    if G_proj.number_of_nodes() < 10 or G_proj.number_of_edges() == 0:
        return float("nan")

    lcc_nodes = max(nx.connected_components(G_proj), key=len)
    LCC = G_proj.subgraph(lcc_nodes).copy()

    n = LCC.number_of_nodes()
    k = 2.0 * LCC.number_of_edges() / n
    if k < 2 or n < 10:
        return float("nan")

    C_rand = k / n
    L_rand = np.log(n) / np.log(k) if k > 1 else float("inf")

    if clustering <= 0 or C_rand <= 0:
        return float("nan")

    if n > 500:
        sample_nodes = np.random.choice(list(LCC.nodes()), size=500, replace=False)
        total, count = 0.0, 0
        for src in sample_nodes:
            lengths = nx.single_source_shortest_path_length(LCC, src)
            total += sum(lengths.values())
            count += len(lengths) - 1
        L = total / count if count > 0 else float("inf")
    else:
        L = nx.average_shortest_path_length(LCC)

    if L <= 0 or L_rand <= 0:
        return float("nan")

    sigma = (clustering / C_rand) / (L / L_rand)
    return float(sigma)


def compute_modularity(G):
    if G.number_of_edges() == 0:
        return 0.0
    communities = nx_comm.greedy_modularity_communities(G)
    return float(nx_comm.modularity(G, communities))


def compute_metrics(W_list):
    G, pre_nodes, post_nodes = build_graph(W_list)

    if G.number_of_nodes() == 0:
        return {}

    degrees = np.array([d for _, d in G.degree()])
    deg_mean = float(np.mean(degrees))
    deg_std = float(np.std(degrees))

    skew = float(np.mean(((degrees - deg_mean) / deg_std) ** 3)) \
        if deg_std > 0 else 0.0

    G_proj = project_graph(G, post_nodes)

    clustering = nx.average_clustering(G_proj) if G_proj.number_of_nodes() > 0 else 0.0

    if G.number_of_edges() > 0:
        assortativity = float(nx.degree_assortativity_coefficient(G))
    else:
        assortativity = float("nan")

    n = G.number_of_nodes()
    m = G.number_of_edges()
    density = float(nx.density(G))

    lcc_nodes = max(nx.connected_components(G), key=len)
    LCC = G.subgraph(lcc_nodes).copy()
    lcc_n = LCC.number_of_nodes()
    if lcc_n > 500:
        sample = np.random.choice(list(LCC.nodes()), size=500, replace=False)
        total, count = 0.0, 0
        eff_sum = 0.0
        for src in sample:
            lengths = nx.single_source_shortest_path_length(LCC, src)
            total += sum(lengths.values())
            count += len(lengths) - 1
            for tgt, d in lengths.items():
                if tgt != src and d > 0:
                    eff_sum += 1.0 / d
        avg_path_length = total / count if count > 0 else float("nan")
        n_pairs = 500 * (lcc_n - 1)
        global_efficiency = eff_sum / n_pairs if n_pairs > 0 else 0.0
    elif lcc_n >= 2:
        avg_path_length = float(nx.average_shortest_path_length(LCC))
        global_efficiency = float(nx.global_efficiency(LCC))
    else:
        avg_path_length = float("nan")
        global_efficiency = 0.0

    k_sample = min(200, n)
    bc = nx.betweenness_centrality(G, k=k_sample, normalized=True)
    bc_vals = np.array(list(bc.values()))
    betweenness_mean = float(np.mean(bc_vals))
    betweenness_max = float(np.max(bc_vals))

    alpha, alpha_r2 = compute_power_law_alpha(degrees)

    sigma = compute_small_world_sigma(G_proj, clustering)

    modularity = compute_modularity(G)

    degree_sequence = sorted(degrees.tolist(), reverse=True)

    return {
        "degree_mean":       deg_mean,
        "degree_std":        deg_std,
        "degree_skew":       skew,
        "clustering":        clustering,
        "assortativity":     assortativity,
        "density":           density,
        "avg_path_length":   avg_path_length,
        "global_efficiency": global_efficiency,
        "betweenness_mean":  betweenness_mean,
        "betweenness_max":   betweenness_max,
        "n_nodes":           n,
        "n_edges":           m,
        "power_law_alpha":   alpha,
        "power_law_r2":      alpha_r2,
        "small_world_sigma": sigma,
        "modularity":        modularity,
        "degree_sequence":   degree_sequence,
    }


def run_experiment(run_id, X_train, Y_train, X_test, Y_test):
    LOGGER.info("Starting run %02d", run_id)
    np.random.seed(run_id)

    model = SET_MLP(
        (784, HIDDEN, HIDDEN, HIDDEN, 10),
        (Relu, Relu, Relu, Sigmoid),
        epsilon=EPSILON
    )

    metrics_over_time = []
    training_loss_history = []

    for epoch in range(1, EPOCHS + 1):
        epoch_metrics = model.fit(
            X_train, Y_train,
            x_test=X_test, y_test=Y_test,
            loss=MSE,
            epochs=1,
            batch_size=BATCH_SIZE,
            learning_rate=LEARNING_RATE,
            momentum=MOMENTUM,
            weight_decay=WEIGHT_DECAY,
            zeta=ZETA,
            testing=False,
            save_filename=""
        )

        train_loss = float(epoch_metrics[0, 0])
        training_loss_history.append({"epoch": epoch, "train_loss": train_loss})

        if epoch < EPOCHS:
            t_evo_start = datetime.datetime.now()
            model.weightsEvolution_Amar()
            t_evo = datetime.datetime.now() - t_evo_start
            print(f"  Weights evolution time: {t_evo}")

        if epoch % SNAPSHOT_FREQ == 0 or epoch == EPOCHS:
            save_topology_snapshot(model, run_id, epoch)

            snap_acc, _ = model.predict(X_test, Y_test, batch_size=1)
            snap_acc = float(snap_acc)

            m = compute_metrics([model.w[i] for i in sorted(model.w.keys())])
            m["epoch"] = epoch
            m["val_acc"] = snap_acc
            m["train_loss"] = train_loss
            metrics_over_time.append(m)
            sigma_str = f"{m['small_world_sigma']:.3f}" if np.isfinite(m["small_world_sigma"]) else "NaN"
            LOGGER.info(
                "run=%02d epoch=%03d | acc=%.4f loss=%.4f deg=%.2f "
                "clust=%.4f sigma=%s alpha=%.2f Q=%.4f assort=%.4f",
                run_id,
                epoch,
                snap_acc,
                train_loss,
                m["degree_mean"],
                m["clustering"],
                sigma_str,
                m["power_law_alpha"],
                m["modularity"],
                m["assortativity"],
            )

    val_acc = metrics_over_time[-1]["val_acc"] if metrics_over_time else 0.0
    LOGGER.info("Completed run %02d | final val_acc=%.4f", run_id, val_acc)

    return {
        "run_id":               run_id,
        "val_acc":              val_acc,
        "metrics_over_time":    metrics_over_time,
        "training_loss_history": training_loss_history,
    }


def print_correlations(all_results):
    accs    = [r["val_acc"] for r in all_results]
    metrics = [
        "degree_mean", "degree_std", "degree_skew", "clustering",
        "assortativity", "density", "avg_path_length", "global_efficiency",
        "betweenness_mean", "betweenness_max",
        "power_law_alpha", "small_world_sigma", "modularity",
    ]

    LOGGER.info("Spearman correlations (final epoch) with val_acc")
    for m in metrics:
        vals = []
        matched_accs = []
        for r, a in zip(all_results, accs):
            if r["metrics_over_time"]:
                v = r["metrics_over_time"][-1].get(m)
                if v is not None and np.isfinite(v):
                    vals.append(v)
                    matched_accs.append(a)
        if len(vals) < 3:
            continue
        rho, p = spearmanr(vals, matched_accs)
        sig = "***" if p < 0.001 else "** " if p < 0.01 else "*  " if p < 0.05 else "   "
        LOGGER.info("%s rho=%+.3f p=%.4f %s", f"{m:20s}", rho, p, sig)


def build_final_rows(all_results):
    metric_keys = [
        "epoch", "degree_mean", "degree_std", "degree_skew",
        "clustering", "assortativity", "density", "avg_path_length",
        "global_efficiency", "betweenness_mean", "betweenness_max",
        "n_nodes", "n_edges",
        "power_law_alpha", "power_law_r2", "small_world_sigma", "modularity",
    ]
    rows = []
    for r in all_results:
        row = {"run_id": r["run_id"], "val_acc": float(r["val_acc"])}
        row.update({k: None for k in metric_keys})
        if r["metrics_over_time"]:
            final = r["metrics_over_time"][-1]
            for k in metric_keys:
                if k in final:
                    row[k] = final[k]
        rows.append(row)
    rows.sort(key=lambda x: x["val_acc"], reverse=True)
    return rows


def write_summary_files(all_results):
    rows = build_final_rows(all_results)

    with open(os.path.join(RESULTS_DIR, "final_metrics.json"), "w") as f:
        json.dump(rows, f, indent=2)

    fieldnames = [
        "run_id", "val_acc", "epoch",
        "degree_mean", "degree_std", "degree_skew",
        "clustering", "assortativity", "density", "avg_path_length",
        "global_efficiency", "betweenness_mean", "betweenness_max",
        "n_nodes", "n_edges",
        "power_law_alpha", "power_law_r2", "small_world_sigma", "modularity",
    ]
    with open(os.path.join(RESULTS_DIR, "leaderboard.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    best = rows[0] if rows else {}
    with open(os.path.join(RESULTS_DIR, "best_run.json"), "w") as f:
        json.dump(best, f, indent=2)
    LOGGER.info(
        "Updated summary files in %s | runs=%d best_run=%s best_val_acc=%s",
        RESULTS_DIR,
        len(rows),
        best.get("run_id"),
        best.get("val_acc"),
    )


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    LOGGER.info(
        "Starting experiments | runs=%d epochs=%d snapshot_freq=%d results_dir=%s",
        N_RUNS,
        EPOCHS,
        SNAPSHOT_FREQ,
        RESULTS_DIR,
    )

    X_train, Y_train, X_test, Y_test = load_fashion_mnist()

    all_results = []

    for run_id in range(N_RUNS):
        result = run_experiment(run_id, X_train, Y_train, X_test, Y_test)
        all_results.append(result)

        out_path = os.path.join(RESULTS_DIR, "all_results.json")
        with open(out_path, "w") as f:
            json.dump(all_results, f, indent=2)
        LOGGER.info("Wrote incremental results to %s", out_path)
        write_summary_files(all_results)

    LOGGER.info("All %d runs complete. Results saved to %s/all_results.json", N_RUNS, RESULTS_DIR)
    print_correlations(all_results)


if __name__ == "__main__":
    main()
