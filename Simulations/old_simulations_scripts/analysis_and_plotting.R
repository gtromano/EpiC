
##### ANALYSIS OF 1 - CONTROL (NO CHANGE) ######


library(tidyverse)
library(plotly)
library(gridExtra)
library(cowplot)


library(reticulate)
use_python(".venv/bin/python")
pd <- import("pandas")
pickle_data <- pd$read_pickle("Simulations/outputs/1_control_outputs_medium_iterations.pkl")
tot_res <- tibble(pickle_data)


# Unnest cp_est column and create a detected flag
edited <- tot_res |> mutate(
  max_cusum = map_dbl(cusum, max),
  min_cusum = map_dbl(cusum, min),
  beta_est = map_dbl(est_model_p, \(p) p$beta),
  gamma_est = map_dbl(est_model_p, \(p) p$gamma),
  gamma_est = map_dbl(est_model_p, \(p) p$gamma),
  pI_est = map_dbl(est_model_p, \(p) p$p_0I), 
  qI_est = map_dbl(est_model_p, \(p) p$q_I),
  epsilon_beta = abs(beta - beta_est),
  epsilon_gamma = abs(gamma - gamma_est),
  epsilon_qI = abs(q_I - qI_est),
  epsilon_p_0I = abs(p_0I - pI_est),
  q_vec = paste(q_S, q_I, q_R), 
  p_0vec = paste(p_0I, p_0R), 
  N = as.factor(N)
)


### saving thresholds for runs

thresholds <- edited |> 
  filter(q_I == 0.11, p_0I == 0.01, N == 1e6) |>
  group_by(configuration) |>
  summarise(tresh = quantile(max_cusum, probs = .95)) |> deframe()

write.csv(thresholds, file = "Simulations/thresholds.csv", row.names = FALSE)



# beta error
ggplot(edited, aes(y = epsilon_beta, x = configuration, col = N)) +
  geom_boxplot() +
  facet_wrap(q_vec~p_0vec) +
  scale_y_log10()



# beta error
ggplot(edited, aes(y = epsilon_beta, x = configuration, lty = as.factor(beta), col = N)) +
  geom_boxplot() +
  facet_wrap(q_vec~p_0vec) +
  scale_y_log10()

# qI error
ggplot(edited, aes(y = epsilon_qI, x = configuration, lty = as.factor(beta), col = N)) +
  geom_boxplot() +
  facet_wrap(q_vec~p_0vec) +
  scale_y_log10

# gamma error
ggplot(edited, aes(y = epsilon_gamma, x = configuration, col = N)) +
  geom_boxplot() +
  facet_wrap(q_vec~p_0vec) +
  scale_y_log10()

# gamma error
ggplot(edited, aes(y = epsilon_gamma, x = configuration,  lty = as.factor(gamma), col = N)) +
  geom_boxplot() +
  facet_wrap(q_vec~p_0vec) +
  scale_y_log10()


# cusum stat
ggplot(edited, aes(y = max_cusum, x = configuration, lty = as.factor(beta), col = N)) +
  geom_boxplot() +
  facet_wrap(q_vec~p_0vec)



zoom <- edited |> filter(
  max_cusum > 10) |>
  arrange(max_cusum)

l = 1
u <- nrow(zoom)

for (i in l:u) {
  par(mfrow=c(2, 1))
  zoom[i, ]$cusum[[1]] |> plot(main = i)
  text(x = 150, y = max(zoom[i, ]$cusum[[1]] - 10), map2(names(zoom[i, ]$est_model_p[[1]]), zoom[i, ]$est_model_p[[1]], ~ paste(.x, round(.y, 3))) |> reduce (paste))
  zoom[i, ]$y_m[[1]] |> plot(main = zoom[i, ]$configuration)
  # add an annotation on the plot
  text(x = 150, y = max(zoom[i, ]$y_m[[1]] - 100), paste("beta", zoom[i, ]$beta, "gamma", zoom[i, ]$gamma, "qi", zoom[i, ]$q_I))
}



# save the zoomed cases to a separate r file
to_save <- zoom[c(24, 23, 22), ]

for (i in 1:nrow(to_save)) {
  # save the zoomed cases to a csv file
  z <- to_save[i, ]
  write.csv(z$y_m[[1]], file = paste("Workbench/broken_cases/adam0.05_0.9/", z$reps, "beta", z$beta, "gamma", z$gamma, "qI", z$q_I, "p0I", z$p_0I, "N", z$N, "conf", z$configuration,".csv", sep = "_"))
}


# grouping them based on the beta error 
zoom <- edited |> filter(
  abs(epsilon_beta) > 0.1) |>
  arrange(abs(epsilon_beta))

zoom |> group_by(configuration) |> summarise(n = n())

l = 1
u <- nrow(zoom)

for (i in l:u) {
  par(mfrow=c(2, 1))
  zoom[i, ]$cusum[[1]] |> plot(main = i)
  text(x = 150, y = max(zoom[i, ]$cusum[[1]] - 10), map2(names(zoom[i, ]$est_model_p[[1]]), zoom[i, ]$est_model_p[[1]], ~ paste(.x, round(.y, 3))) |> reduce (paste))
  zoom[i, ]$y_m[[1]] |> plot(main = zoom[i, ]$configuration)
  # add an annotation on the plot
  text(x = 150, y = max(zoom[i, ]$y_m[[1]] - 100), paste("beta", zoom[i, ]$beta, "gamma", zoom[i, ]$gamma, "qi", zoom[i, ]$q_I))
}

# grouping them based on the gamma error 
zoom <- edited |> filter(
  abs(epsilon_p_0I) > 0.01) |>
  arrange(abs(epsilon_p_0I))

zoom |> group_by(configuration) |> summarise(n = n())

l = 1
u <- nrow(zoom)

for (i in l:u) {
  par(mfrow=c(2, 1))
  zoom[i, ]$cusum[[1]] |> plot(main = i)
  text(x = 150, y = max(zoom[i, ]$cusum[[1]] - 10), map2(names(zoom[i, ]$est_model_p[[1]]), zoom[i, ]$est_model_p[[1]], ~ paste(.x, round(.y, 3))) |> reduce (paste))
  zoom[i, ]$y_m[[1]] |> plot(main = zoom[i, ]$configuration)
  # add an annotation on the plot
  text(x = 150, y = max(zoom[i, ]$y_m[[1]] - 100), paste("beta", zoom[i, ]$beta, "gamma", zoom[i, ]$gamma, "qi", zoom[i, ]$q_I))
}


# Florian's analysis

# grouping them based on the beta error 
zoom <- edited |> 
  filter(configuration == "bT") |>
  arrange(-abs(epsilon_beta))

sum(zoom$epsilon_beta > 0.01)

# save the zoomed cases to a separate r file
to_save <- zoom[1:sum(zoom$epsilon_beta > 0.01), ]

for (i in 1:nrow(to_save)) {
  # save the zoomed cases to a csv file
  z <- to_save[i, ]
  write.csv(z$y_m[[1]], file = paste("Workbench/broken_cases/bT_ParamEstimate/", z$reps, "beta", z$beta, "gamma", z$gamma, "qI", z$q_I, "p0I", z$p_0I, "N", z$N, "conf", z$configuration,".csv", sep = "_"))
}

zoom <- edited |> 
  filter(configuration == "bT") |>
  arrange(-max_cusum)

sum(zoom$max_cusum > 10)

# save the zoomed cases to a separate r file
to_save <- zoom[1:sum(zoom$max_cusum > 10), ]

for (i in 1:nrow(to_save)) {
  # save the zoomed cases to a csv file
  z <- to_save[i, ]
  write.csv(z$y_m[[1]], file = paste("Workbench/broken_cases/bT_LargeCUSUM/", z$reps, "beta", z$beta, "gamma", z$gamma, "qI", z$q_I, "p0I", z$p_0I, "N", z$N, "conf", z$configuration,".csv", sep = "_"))
}

zoom <- edited |> 
  filter(configuration == "bT") |>
  arrange(min_cusum)

sum(zoom$min_cusum < -1)


# save the zoomed cases to a separate r file
to_save <- zoom[1:sum(zoom$min_cusum < -1), ]

for (i in 1:nrow(to_save)) {
  # save the zoomed cases to a csv file
  z <- to_save[i, ]
  write.csv(z$y_m[[1]], file = paste("Workbench/broken_cases/bT_NegativeCUSUM/", z$reps, "beta", z$beta, "gamma", z$gamma, "qI", z$q_I, "p0I", z$p_0I, "N", z$N, "conf", z$configuration,".csv", sep = "_"))
}

## gamma

# grouping them based on the beta error 
zoom <- edited |> 
  filter(configuration == "bT_gF") |>
  arrange(-abs(epsilon_beta))

sum(zoom$epsilon_beta > 0.05)

# save the zoomed cases to a separate r file
to_save <- zoom[1:sum(zoom$epsilon_beta > 0.05), ]

for (i in 1:nrow(to_save)) {
  # save the zoomed cases to a csv file
  z <- to_save[i, ]
  write.csv(z$y_m[[1]], file = paste("Workbench/broken_cases/bT_gF_ParamEstimate/", z$reps, "beta", z$beta, "gamma", z$gamma, "qI", z$q_I, "p0I", z$p_0I, "N", z$N, "conf", z$configuration,".csv", sep = "_"))
}

# grouping them based on the beta error 
zoom <- edited |> 
  filter(configuration == "bT_gF") |>
  arrange(-abs(epsilon_gamma))

sum(zoom$epsilon_gamma > 0.05)

# save the zoomed cases to a separate r file
to_save <- zoom[1:sum(zoom$epsilon_gamma > 0.05), ]

for (i in 1:nrow(to_save)) {
  # save the zoomed cases to a csv file
  z <- to_save[i, ]
  write.csv(z$y_m[[1]], file = paste("Workbench/broken_cases/bT_gF_ParamEstimate/", z$reps, "beta", z$beta, "gamma", z$gamma, "qI", z$q_I, "p0I", z$p_0I, "N", z$N, "conf", z$configuration,".csv", sep = "_"))
}

zoom <- edited |> 
  filter(configuration == "bT_gF") |>
  arrange(-max_cusum)

sum(zoom$max_cusum > 10)

# save the zoomed cases to a separate r file
to_save <- zoom[1:sum(zoom$max_cusum > 10), ]

for (i in 1:nrow(to_save)) {
  # save the zoomed cases to a csv file
  z <- to_save[i, ]
  write.csv(z$y_m[[1]], file = paste("Workbench/broken_cases/bT_gF_LargeCUSUM/", z$reps, "beta", z$beta, "gamma", z$gamma, "qI", z$q_I, "p0I", z$p_0I, "N", z$N, "conf", z$configuration,".csv", sep = "_"))
}


zoom <- edited |> 
  filter(configuration == "bT_gF") |>
  arrange(min_cusum)

sum(zoom$min_cusum < -1.5)

# save the zoomed cases to a separate r file
to_save <- zoom[1:sum(zoom$min_cusum < -1.5), ]

for (i in 1:nrow(to_save)) {
  # save the zoomed cases to a csv file
  z <- to_save[i, ]
  write.csv(z$y_m[[1]], file = paste("Workbench/broken_cases/bT_gF_NegativeCUSUM/", z$reps, "beta", z$beta, "gamma", z$gamma, "qI", z$q_I, "p0I", z$p_0I, "N", z$N, "conf", z$configuration,".csv", sep = "_"))
}


## bT_gF_qIF

# grouping them based on the beta error 
zoom <- edited |> 
  filter(configuration == "bT_gF_qIF") |>
  arrange(-abs(epsilon_beta))

sum(zoom$epsilon_beta > 0.06)

# save the zoomed cases to a separate r file
to_save <- zoom[1:sum(zoom$epsilon_beta > 0.06), ]

for (i in 1:nrow(to_save)) {
  # save the zoomed cases to a csv file
  z <- to_save[i, ]
  write.csv(z$y_m[[1]], file = paste("Workbench/broken_cases/bT_gF_qIF_ParamEstimate/", z$reps, "beta", z$beta, "gamma", z$gamma, "qI", z$q_I, "p0I", z$p_0I, "N", z$N, "conf", z$configuration,".csv", sep = "_"))
}

zoom <- edited |> 
  filter(configuration == "bT_gF_qIF") |>
  arrange(-abs(epsilon_gamma))

sum(zoom$epsilon_gamma > 0.05)

# save the zoomed cases to a separate r file
to_save <- zoom[1:sum(zoom$epsilon_gamma > 0.05), ]

for (i in 1:nrow(to_save)) {
  # save the zoomed cases to a csv file
  z <- to_save[i, ]
  write.csv(z$y_m[[1]], file = paste("Workbench/broken_cases/bT_gF_qIF_ParamEstimate/", z$reps, "beta", z$beta, "gamma", z$gamma, "qI", z$q_I, "p0I", z$p_0I, "N", z$N, "conf", z$configuration,".csv", sep = "_"))
}


zoom <- edited |> 
  filter(configuration == "bT_gF_qIF") |>
  arrange(-abs(epsilon_qI))

sum(zoom$epsilon_qI > 0.035)

# save the zoomed cases to a separate r file
to_save <- zoom[1:sum(zoom$epsilon_qI > 0.035), ]

for (i in 1:nrow(to_save)) {
  # save the zoomed cases to a csv file
  z <- to_save[i, ]
  write.csv(z$y_m[[1]], file = paste("Workbench/broken_cases/bT_gF_qIF_ParamEstimate/", z$reps, "beta", z$beta, "gamma", z$gamma, "qI", z$q_I, "p0I", z$p_0I, "N", z$N, "conf", z$configuration,".csv", sep = "_"))
}


zoom <- edited |> 
  filter(configuration == "bT_gF_qIF") |>
  arrange(-max_cusum)

sum(zoom$max_cusum > 10)

# save the zoomed cases to a separate r file
to_save <- zoom[1:sum(zoom$max_cusum > 10), ]

for (i in 1:nrow(to_save)) {
  # save the zoomed cases to a csv file
  z <- to_save[i, ]
  write.csv(z$y_m[[1]], file = paste("Workbench/broken_cases/bT_gF_qIF_LargeCUSUM/", z$reps, "beta", z$beta, "gamma", z$gamma, "qI", z$q_I, "p0I", z$p_0I, "N", z$N, "conf", z$configuration,".csv", sep = "_"))
}


zoom <- edited |> 
  filter(configuration == "bT_gF_qIF") |>
  arrange(min_cusum)

sum(zoom$min_cusum < -1.5)

# save the zoomed cases to a separate r file
to_save <- zoom[1:sum(zoom$min_cusum < -1.5), ]

for (i in 1:nrow(to_save)) {
  # save the zoomed cases to a csv file
  z <- to_save[i, ]
  write.csv(z$y_m[[1]], file = paste("Workbench/broken_cases/bT_gF_qIF_NegativeCUSUM/", z$reps, "beta", z$beta, "gamma", z$gamma, "qI", z$q_I, "p0I", z$p_0I, "N", z$N, "conf", z$configuration,".csv", sep = "_"))
}


## bT_gF_pIF_qIF

# grouping them based on the beta error 
zoom <- edited |> 
  filter(configuration == "bT_gF_pIF_qIF") |>
  arrange(-abs(epsilon_beta))

sum(zoom$epsilon_beta > 0.13)

# save the zoomed cases to a separate r file
to_save <- zoom[1:sum(zoom$epsilon_beta > 0.13), ]

for (i in 1:nrow(to_save)) {
  # save the zoomed cases to a csv file
  z <- to_save[i, ]
  write.csv(z$y_m[[1]], file = paste("Workbench/broken_cases/bT_gF_pIF_qIF_ParamEstimate/", z$reps, "beta", z$beta, "gamma", z$gamma, "qI", z$q_I, "p0I", z$p_0I, "N", z$N, "conf", z$configuration,".csv", sep = "_"))
}

zoom <- edited |> 
  filter(configuration == "bT_gF_pIF_qIF") |>
  arrange(-abs(epsilon_gamma))

sum(zoom$epsilon_gamma > 0.18)

# save the zoomed cases to a separate r file
to_save <- zoom[1:sum(zoom$epsilon_gamma > 0.18), ]

for (i in 1:nrow(to_save)) {
  # save the zoomed cases to a csv file
  z <- to_save[i, ]
  write.csv(z$y_m[[1]], file = paste("Workbench/broken_cases/bT_gF_pIF_qIF_ParamEstimate/", z$reps, "beta", z$beta, "gamma", z$gamma, "qI", z$q_I, "p0I", z$p_0I, "N", z$N, "conf", z$configuration,".csv", sep = "_"))
}


zoom <- edited |> 
  filter(configuration == "bT_gF_pIF_qIF") |>
  arrange(-abs(epsilon_qI))

sum(zoom$epsilon_qI > 0.17)

# save the zoomed cases to a separate r file
to_save <- zoom[1:sum(zoom$epsilon_qI > 0.17), ]

for (i in 1:nrow(to_save)) {
  # save the zoomed cases to a csv file
  z <- to_save[i, ]
  write.csv(z$y_m[[1]], file = paste("Workbench/broken_cases/bT_gF_pIF_qIF_ParamEstimate/", z$reps, "beta", z$beta, "gamma", z$gamma, "qI", z$q_I, "p0I", z$p_0I, "N", z$N, "conf", z$configuration,".csv", sep = "_"))
}


zoom <- edited |> 
  filter(configuration == "bT_gF_pIF_qIF") |>
  arrange(-abs(epsilon_p_0I))

sum(zoom$epsilon_p_0I > 0.17)

# save the zoomed cases to a separate r file
to_save <- zoom[1:sum(zoom$epsilon_p_0I > 0.17), ]

for (i in 1:nrow(to_save)) {
  # save the zoomed cases to a csv file
  z <- to_save[i, ]
  write.csv(z$y_m[[1]], file = paste("Workbench/broken_cases/bT_gF_pIF_qIF_ParamEstimate/", z$reps, "beta", z$beta, "gamma", z$gamma, "qI", z$q_I, "p0I", z$p_0I, "N", z$N, "conf", z$configuration,".csv", sep = "_"))
}


zoom <- edited |> 
  filter(configuration == "bT_gF_pIF_qIF") |>
  arrange(-max_cusum)

sum(zoom$max_cusum > 10)

# save the zoomed cases to a separate r file
to_save <- zoom[1:sum(zoom$max_cusum > 10), ]

for (i in 1:nrow(to_save)) {
  # save the zoomed cases to a csv file
  z <- to_save[i, ]
  write.csv(z$y_m[[1]], file = paste("Workbench/broken_cases/bT_gF_pIF_qIF_LargeCUSUM/", z$reps, "beta", z$beta, "gamma", z$gamma, "qI", z$q_I, "p0I", z$p_0I, "N", z$N, "conf", z$configuration,".csv", sep = "_"))
}


zoom <- edited |> 
  filter(configuration == "bT_gF_pIF_qIF") |>
  arrange(min_cusum)

sum(zoom$min_cusum < -1)

# save the zoomed cases to a separate r file
to_save <- zoom[1:sum(zoom$min_cusum < -1.5), ]

for (i in 1:nrow(to_save)) {
  # save the zoomed cases to a csv file
  z <- to_save[i, ]
  write.csv(z$y_m[[1]], file = paste("Workbench/broken_cases/bT_gF_pIF_qIF_NegativeCUSUM/", z$reps, "beta", z$beta, "gamma", z$gamma, "qI", z$q_I, "p0I", z$p_0I, "N", z$N, "conf", z$configuration,".csv", sep = "_"))
}
  
##### ANALYSIS OF 3 - MULTIPLE CHANGES IN BETA ######


library(tidyverse)
library(plotly)
library(gridExtra)
library(cowplot)


library(reticulate)
use_python(".venv/bin/python")
pd <- import("pandas")
pickle_data <- pd$read_pickle("Simulations/combined_results.pkl")
tot_res <- tibble(pickle_data)


# Unnest cp_est column and create a detected flag
tot_res_long <- tot_res %>%
  unnest(cp_est) %>%
  mutate(detected = cp_est > 0)

# Create the histogram plot with facets based on configuration, N, delta_b1, and delta_b2.
hist_plot <- ggplot(tot_res_long, aes(x = cp_est, fill = detected)) +
  geom_histogram(binwidth = 1) +
  labs(x = "Estimated Changepoints",
       y = "Count") +
  facet_grid(configuration + N ~ delta_b1 + delta_b2) + 
  theme_minimal()

hist_plot |> ggplotly()

# Now prepare the data for the example time series plot.
# Assume that each row in tot_res has a list column y_m containing a numeric vector,
# and we want to plot y_m[[1]] for each observation.

# First, extract the first series from y_m
tot_res_example <- tot_res %>%
  filter(N == 1e6, configuration == "bT", reps == 1) %>%
  mutate(time = map(y_m, ~ seq_along(.x))) %>%
  # unnest both time and example_series so that we have one row per time point per observation
  unnest(c(time, y_m))

# Create the time series plot with the same facet structure.
# We use the same faceting variables. Adjust the aesthetics as needed.
ts_plot <- ggplot(tot_res_example, aes(x = time, y = y_m)) +
  geom_line() +
  labs(x = "Time", y = "y_m (example)") +
  facet_grid(. ~ delta_b1 + delta_b2) +
  theme_minimal()


# Print the combined plot
combined_plot <- plot_grid(ts_plot, hist_plot, ncol = 1, align = "v", rel_heights = c(1, 1))

# Display the combined plot
print(combined_plot)



##### ANALYSIS OF 4 - CONTROL (RANGING T) ######


library(tidyverse)
library(plotly)
library(gridExtra)
library(cowplot)


library(reticulate)
use_python(".venv/bin/python")
pd <- import("pandas")
pickle_data <- pd$read_pickle("Simulations/outputs/4_control_T_outputs.pkl")
tot_res <- tibble(pickle_data)


# Unnest cp_est column and create a detected flag
edited <- tot_res |> mutate(
  max_cusum = map_dbl(cusum, max),
  min_cusum = map_dbl(cusum, min),
  beta_est = map_dbl(est_model_p, \(p) p$beta),
  gamma_est = map_dbl(est_model_p, \(p) p$gamma),
  gamma_est = map_dbl(est_model_p, \(p) p$gamma),
  pI_est = map_dbl(est_model_p, \(p) p$p_0I), 
  qI_est = map_dbl(est_model_p, \(p) p$q_I),
  epsilon_beta = abs(beta - beta_est),
  epsilon_gamma = abs(gamma - gamma_est),
  epsilon_qI = abs(q_I - qI_est),
  epsilon_p_0I = abs(p_0I - pI_est),
  q_vec = paste(q_S, q_I, q_R), 
  p_0vec = paste(p_0I, p_0R), 
  N = as.factor(N),
  T = as.factor(T)
)


# beta error
ggplot(edited, aes(y = epsilon_beta, x = configuration, col = N)) +
  geom_boxplot() +
  facet_wrap(T~.) +
  scale_y_log10()

# beta error
ggplot(edited, aes(y = epsilon_beta, x = configuration, lty = as.factor(beta), col = N)) +
  geom_boxplot() +
  facet_wrap(T~.) +
  scale_y_log10()

# gamma error
ggplot(edited, aes(y = epsilon_gamma, x = configuration, col = N)) +
  geom_boxplot() +
  facet_wrap(T~.) +
  scale_y_log10()

# cusum stat
ggplot(edited, aes(y = max_cusum, x = configuration, lty = as.factor(beta), col = N)) +
  geom_boxplot() +
  facet_grid(.~T)
