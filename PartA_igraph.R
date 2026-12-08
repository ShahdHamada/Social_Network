# ============================================================
# Part A - Social Network Analysis with igraph (R)
# Dataset: email-Eu-core (SNAP)
# Files needed (unzipped from the .gz files), anywhere in the project folder:
#   email-Eu-core.txt
#   email-Eu-core-department-labels.txt
# The script finds them automatically (also inside a same-name folder).
# Run:  Rscript PartA_igraph.R     (or source() it in RStudio)
# Plots are saved in the folder "PartA_plots", tables in "PartA_tables".
# ============================================================
library(igraph)
set.seed(42)

# ---------- 0. Find the project folder and the data files automatically ----------
get_script_dir <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  f <- sub("^--file=", "", args[grepl("^--file=", args)])           # Rscript PartA_igraph.R
  if (length(f) == 1) return(dirname(normalizePath(f)))
  of <- tryCatch(sys.frame(1)$ofile, error = function(e) NULL)       # source("PartA_igraph.R")
  if (!is.null(of)) return(dirname(normalizePath(of)))
  if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) {   # RStudio, Ctrl+Enter
    p <- tryCatch(rstudioapi::getSourceEditorContext()$path, error = function(e) "")
    if (nzchar(p)) return(dirname(normalizePath(p)))
  }
  getwd()
}
home <- Sys.getenv("USERPROFILE", unset = Sys.getenv("HOME"))
search_dirs <- unique(c(get_script_dir(), getwd(),
                        file.path(home, "Downloads", "Social_Network_Project", "Social_Network_Project"),
                        file.path(home, "Downloads", "Social_Network_Project"),
                        file.path(home, "Desktop", "Social_Network_Project")))
search_dirs <- search_dirs[dir.exists(search_dirs)]

find_data <- function(name) {
  for (d in search_dirs) {
    p <- file.path(d, name)
    if (file.exists(p) && !dir.exists(p)) return(p)                  # the file itself
    p2 <- file.path(d, name, name)
    if (file.exists(p2) && !dir.exists(p2)) return(p2)               # file inside a folder with the same name
  }
  stop("Cannot find '", name, "'. Unzip the .gz file and put it in: ", search_dirs[1])
}
edges_file  <- find_data("email-Eu-core.txt")
labels_file <- find_data("email-Eu-core-department-labels.txt")
setwd(search_dirs[1])                                                # outputs are saved next to the script
cat("Using data files:\n  ", edges_file, "\n  ", labels_file, "\nOutputs will be saved in:", getwd(), "\n\n")

dir.create("PartA_plots", showWarnings = FALSE)
dir.create("PartA_tables", showWarnings = FALSE)

# ---------- 1. Load data ----------
edges  <- read.table(edges_file, col.names = c("src", "dst"))
labels <- read.table(labels_file, col.names = c("node", "dept"))
cat("Edge records:", nrow(edges), "| people:", nrow(labels), "| departments:", length(unique(labels$dept)), "\n")
cat("Duplicate edge rows:", sum(duplicated(edges)), "| self-loops:", sum(edges$src == edges$dst), "\n")

# raw directed graph (keep all 1,005 people, even those with no emails)
vertices <- data.frame(name = as.character(labels$node), dept = labels$dept)
g_raw <- graph_from_data_frame(data.frame(from = as.character(edges$src), to = as.character(edges$dst)),
                               directed = TRUE, vertices = vertices)
g_dir <- simplify(g_raw, remove.multiple = TRUE, remove.loops = TRUE)      # cleaned directed graph
g     <- as.undirected(g_dir, mode = "collapse")                            # cleaned undirected graph
cat("Raw directed  :", vcount(g_raw), "nodes,", ecount(g_raw), "edges\n")
cat("Clean directed:", vcount(g_dir), "nodes,", ecount(g_dir), "edges\n")
cat("Undirected    :", vcount(g), "nodes,", ecount(g), "edges\n")
cat("Isolated nodes:", sum(degree(g) == 0), "\n")

# ---------- 2. Node degree ----------
deg <- degree(g)
deg_df <- data.frame(node = V(g)$name, degree = deg)
cat("\n--- Node degree ---\n"); print(summary(deg))
cat("Top 10 nodes by degree:\n"); print(head(deg_df[order(-deg_df$degree), ], 10))
write.csv(deg_df, "PartA_tables/node_degree.csv", row.names = FALSE)

png("PartA_plots/01_degree_distribution.png", width = 900, height = 500)
hist(deg, breaks = 30, col = "steelblue", main = "Degree distribution", xlab = "Node degree", ylab = "Number of nodes")
dev.off()
png("PartA_plots/02_top10_degree.png", width = 900, height = 500)
top10 <- head(deg_df[order(-deg_df$degree), ], 10)
barplot(rev(top10$degree), names.arg = rev(top10$node), horiz = TRUE, las = 1, col = "steelblue",
        main = "Top 10 nodes by degree", xlab = "Degree")
dev.off()

# ---------- 3. Average degree ----------
cat("\n--- Average degree ---\n")
cat("Sum of degrees:", sum(deg), "= 2 x edges =", 2 * ecount(g), "\n")
cat("Average degree:", mean(deg), "\n")

# ---------- 4. Special graphs ----------
cat("\n--- Special graphs ---\n")
n_comp <- components(g)$no
# bipartite_mapping() fails on some igraph versions when the graph is NOT bipartite, so treat an error as FALSE
is_bip <- tryCatch(bipartite_mapping(g)$res, error = function(e) FALSE)
cat("Complete graph :", edge_density(g) == 1, "\n")
cat("Regular graph  :", length(unique(deg)) == 1, "\n")
cat("Tree           :", is_connected(g) && ecount(g) == vcount(g) - 1, "\n")
cat("Forest         :", ecount(g) == vcount(g) - n_comp, "\n")
cat("Bipartite      :", is_bip, "\n")
cat("Connected      :", is_connected(g), "\n")

# ---------- 5. Connectivity ----------
cat("\n--- Connectivity ---\n")
comp <- components(g)
cat("Undirected components:", comp$no, "\n")
cat("Component sizes (largest 10):", head(sort(comp$csize, decreasing = TRUE), 10), "\n")
cat("Isolated nodes:", sum(comp$csize == 1), "\n")
cat("Directed: weakly connected components  :", components(g_dir, mode = "weak")$no, "\n")
cat("Directed: strongly connected components:", components(g_dir, mode = "strong")$no, "\n")
cat("Directed: strongly connected?          :", is_connected(g_dir, mode = "strong"), "\n")
lcc_ids <- which(comp$membership == which.max(comp$csize))
g_lcc <- induced_subgraph(g, lcc_ids)
cat("Largest component:", vcount(g_lcc), "nodes\n")
png("PartA_plots/03_component_sizes.png", width = 900, height = 500)
barplot(sort(comp$csize, decreasing = TRUE), col = "steelblue", main = "Connected component sizes",
        xlab = "Component", ylab = "Number of nodes")
dev.off()

# ---------- 6. Matrix and graph representations ----------
cat("\n--- Representations ---\n")
A <- as.matrix(as_adjacency_matrix(g, sparse = FALSE))
cat("Adjacency matrix:", dim(A)[1], "x", dim(A)[2], "| symmetric:", isSymmetric(A),
    "| sum =", sum(A), "= 2 x edges =", 2 * ecount(g), "\n")
cat("Top-left 10 x 10 block:\n"); print(A[1:10, 1:10])
cat("Row sums equal degrees:", all(rowSums(A) == degree(g)), "\n")

edge_list <- as_edgelist(g)
cat("Edge list rows:", nrow(edge_list), "\n"); print(head(edge_list, 10))
write.csv(edge_list, "PartA_tables/edge_list.csv", row.names = FALSE)

adj_list <- as_adj_list(g)
cat("Adjacency list: node", V(g)$name[1], "->", V(g)$name[as.integer(adj_list[[1]])], "\n")
cat("Total entries:", sum(lengths(adj_list)), "(= 2 x edges)\n")
rebuilt <- graph_from_adjacency_matrix(A, mode = "undirected")
cat("Matrix rebuilds same number of edges:", ecount(rebuilt) == ecount(g), "\n")

# adjacency matrix plot: original order vs sorted by department
ord <- order(V(g)$dept)
png("PartA_plots/04_adjacency_matrix.png", width = 1400, height = 650)
par(mfrow = c(1, 2))
image(1:nrow(A), 1:nrow(A), 1 - A, col = c("black", "white"), zlim = c(0, 1), axes = FALSE,
      xlab = "Node index", ylab = "Node index", main = "Adjacency matrix (original order)")
A2 <- A[ord, ord]
image(1:nrow(A2), 1:nrow(A2), 1 - A2, col = c("black", "white"), zlim = c(0, 1), axes = FALSE,
      xlab = "Node index", ylab = "Node index", main = "Adjacency matrix (sorted by department)")
dev.off()

# ---------- 7. Quantifying social structure ----------
cat("\n--- Quantifying social structure ---\n")
g_rand <- sample_gnm(vcount(g), ecount(g))
g_rand_lcc <- induced_subgraph(g_rand, which(components(g_rand)$membership == which.max(components(g_rand)$csize)))
structure_df <- data.frame(
  Measure = c("Density", "Transitivity (global clustering)", "Average local clustering",
              "Average path length (largest component)", "Diameter (largest component)",
              "Degree assortativity", "Reciprocity (directed)"),
  Email_network = c(edge_density(g), transitivity(g, type = "global"),
                    transitivity(g, type = "average", isolates = "zero"),
                    mean_distance(g_lcc), diameter(g_lcc),
                    assortativity_degree(g), reciprocity(g_dir)),
  Random_graph = c(edge_density(g_rand), transitivity(g_rand, type = "global"),
                   transitivity(g_rand, type = "average", isolates = "zero"),
                   mean_distance(g_rand_lcc), diameter(g_rand_lcc),
                   assortativity_degree(g_rand), NA)
)
structure_df[, 2:3] <- round(structure_df[, 2:3], 4)
print(structure_df)
write.csv(structure_df, "PartA_tables/social_structure.csv", row.names = FALSE)

png("PartA_plots/05_local_clustering.png", width = 900, height = 500)
lc <- transitivity(g, type = "local", isolates = "zero")
hist(lc[deg >= 2], breaks = 30, col = "steelblue", main = "Local clustering coefficient (degree >= 2)",
     xlab = "Local clustering coefficient", ylab = "Number of nodes")
abline(v = transitivity(g_rand, type = "average", isolates = "zero"), col = "red", lty = 2, lwd = 2)
legend("topright", legend = "Random graph average", col = "red", lty = 2)
dev.off()

# ---------- 8. Centrality measures ----------
cat("\n--- Centrality ---\n")
cent <- data.frame(
  node        = V(g)$name,
  dept        = V(g)$dept,
  degree      = degree(g, normalized = TRUE),
  betweenness = betweenness(g, normalized = TRUE),
  closeness   = closeness(g, normalized = TRUE),          # computed inside each component
  pagerank    = page_rank(g_dir)$vector                   # directed graph: who emailed whom
)
for (m in c("degree", "betweenness", "closeness", "pagerank")) {
  cat("\nTop 10 by", m, ":\n")
  print(head(cent[order(-cent[[m]]), c("node", "dept", m)], 10), row.names = FALSE)
}
write.csv(cent, "PartA_tables/centrality.csv", row.names = FALSE)

png("PartA_plots/06_top10_centrality.png", width = 1400, height = 1000)
par(mfrow = c(2, 2), mar = c(4, 5, 3, 1))
for (m in c("degree", "betweenness", "closeness", "pagerank")) {
  t10 <- head(cent[order(-cent[[m]]), ], 10)
  barplot(rev(t10[[m]]), names.arg = rev(t10$node), horiz = TRUE, las = 1, col = "steelblue",
          main = paste("Top 10 by", m), xlab = m)
}
dev.off()

top15 <- head(cent$node[order(-cent$degree)], 15)
g_top <- induced_subgraph(g, top15)
pr <- cent$pagerank[match(V(g_top)$name, cent$node)]
png("PartA_plots/07_top15_subgraph.png", width = 1000, height = 800)
plot(g_top, vertex.size = 10 + 60 * cent$degree[match(V(g_top)$name, cent$node)],
     vertex.color = heat.colors(10)[10 - cut(pr, 10, labels = FALSE) + 1],
     vertex.label.cex = 0.9, main = "Top 15 degree-centrality nodes (size = degree, colour = PageRank)")
dev.off()

# ---------- 9. Community detection + modularity ----------
cat("\n--- Community detection (Louvain) ---\n")
comm <- cluster_louvain(g)
V(g)$community <- membership(comm)
cat("Communities:", length(comm), "| sizes:", sort(sizes(comm), decreasing = TRUE), "\n")
cat("Modularity Q (Louvain):", modularity(comm), "\n")
cat("Modularity of the department partition:", modularity(g, as.integer(factor(V(g)$dept))), "\n")
ep <- ends(g, E(g), names = FALSE)                       # numeric vertex indices
within <- sum(V(g)$community[ep[, 1]] == V(g)$community[ep[, 2]])
cat("Within-community edges:", within, sprintf("(%.1f%%)", 100 * within / ecount(g)), "| between:", ecount(g) - within, "\n")

# similarity between communities and departments (NMI) and purity
cat("NMI (communities vs departments):", compare(as.integer(membership(comm)), as.integer(factor(V(g)$dept)), method = "nmi"), "\n")
tab <- table(V(g)$community, V(g)$dept)
cat("Purity:", sum(apply(tab, 1, max)) / vcount(g), "\n")

# stability over seeds
qs <- sapply(1:10, function(s) { set.seed(s); modularity(cluster_louvain(g)) })
cat("Modularity over 10 seeds: min", min(qs), "mean", mean(qs), "max", max(qs), "\n")

comm_df <- data.frame(community = as.integer(names(sizes(comm))), size = as.integer(sizes(comm)))
write.csv(comm_df, "PartA_tables/community_sizes.csv", row.names = FALSE)
write.csv(data.frame(node = V(g)$name, community = V(g)$community), "PartA_tables/community_membership.csv", row.names = FALSE)

png("PartA_plots/08_community_sizes.png", width = 900, height = 500)
big <- comm_df[comm_df$size > 1, ]
barplot(big$size, names.arg = big$community, col = "steelblue", main = "Community sizes (2+ nodes)",
        xlab = "Community ID", ylab = "Number of nodes")
dev.off()

lay <- layout_with_fr(g_lcc)
cols <- rainbow(max(V(g)$community), alpha = 0.8)
png("PartA_plots/09_network_communities.png", width = 1200, height = 1000)
plot(g_lcc, layout = lay, vertex.size = 2 + 0.15 * degree(g_lcc),
     vertex.color = cols[V(g)$community[match(V(g_lcc)$name, V(g)$name)]],
     vertex.label = NA, edge.width = 0.2, edge.color = rgb(0, 0, 0, 0.05),
     main = "Email network coloured by Louvain community (largest component)")
dev.off()
cat("\nDone. Plots in PartA_plots/, tables in PartA_tables/.\n")