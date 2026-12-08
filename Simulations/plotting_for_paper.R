library(reticulate)
library(ggpubr)
library(tidyverse)
library(dplyr)

use_python(".venv/bin/python")
pd <- import("pandas")
pickle_data <- pd$read_pickle("Simulations/outputs/1_control_outputs.pkl")
tot_res <- tibble(pickle_data)


# Unnest cp_est column and create a detected flag
edited <- tot_res |> mutate(
  configuration = factor(configuration, levels = c("bT", "bT_gF", "bT_gF_qIF", "bT_gF_pIF_qIF")),
  max_cusum = map_dbl(cusum, max),
  min_cusum = map_dbl(cusum, min),
  beta_est = map_dbl(est_model_p, \(p) p$beta),
  gamma_est = map_dbl(est_model_p, \(p) p$gamma),
  gamma_est = map_dbl(est_model_p, \(p) p$gamma),
  pI_est = map_dbl(est_model_p, \(p) p$p_0I), 
  qI_est = map_dbl(est_model_p, \(p) p$q_I),
  `beta error` = abs(beta - beta_est),
  `gamma error` = abs(gamma - gamma_est),
  epsilon_qI = abs(q_I - qI_est),
  epsilon_p_0I = abs(p_0I - pI_est),
  q_vec = paste(q_S, q_I, q_R), 
  p_0vec = paste(p_0I, p_0R), 
  N = as.factor(N),
  beta = as.factor(beta),
  gamma = as.factor(gamma)
)

# beta and gamma in function of N

to_plot <- edited %>% 
  filter(q_I == 0.11, p_0I == 0.01)

# # beta error
# b_epsilon <- ggplot(to_plot, aes(y = `beta error`, x = configuration, lty = beta, col = N)) +
#   geom_boxplot() +
#   scale_y_log10()
# 
# g_epsilon <- ggplot(to_plot %>% filter(`gamma error` > 1e-07), aes(y = `gamma error`, x = configuration, lty = gamma, col = N)) +
#   geom_boxplot() +
#   scale_y_log10()
# 
# ggarrange(b_epsilon, g_epsilon)


# if we want to present results in terms of the r0? 
# Unnest cp_est column and create R0 error
edited <- tot_res |> mutate(
  Configuration = factor(configuration, levels = c("bT", "bT_gF", "bT_gF_qIF", "bT_gF_pIF_qIF")),
  max_cusum = map_dbl(cusum, max),
  min_cusum = map_dbl(cusum, min),
  beta_est = map_dbl(est_model_p, \(p) p$beta),
  gamma_est = map_dbl(est_model_p, \(p) p$gamma),
  pI_est = map_dbl(est_model_p, \(p) p$p_0I), 
  qI_est = map_dbl(est_model_p, \(p) p$q_I),
  
  # Calculate R0 true and estimated
  r0_true = beta / gamma,
  r0_est = beta_est / gamma_est,
  r0_error = abs(r0_true - r0_est),
  
  # Other metadata
  epsilon_qI = abs(q_I - qI_est),
  epsilon_p_0I = abs(p_0I - pI_est),
  q_vec = paste(q_S, q_I, q_R), 
  p_0vec = paste(p_0I, p_0R), 
  N = as.factor(N),
  beta = as.factor(beta),
  gamma = as.factor(gamma),
  `true R0` = as.factor(r0_true),
  `true qI` = as.factor(q_I),
  gamma_rounded = factor(round(as.numeric(as.character(gamma)), 3))  # for plotting
)

# Filter first
to_plot <- edited %>% 
  filter(q_I == 0.11, p_0I == 0.01)

# Plot R0 error
(ggplot(to_plot, aes(y = r0_error, x = Configuration, lty = `true R0`, col = N)) +
  geom_boxplot() +
  scale_y_sqrt() + 
  ylab("R0 error") + 
  theme_minimal())  |> ggsave(filename = "Simulations/figures/r_0_error.pdf", width = 10, height = 5)


# various q configurations
# Filter first
to_plot <- edited %>% 
  filter(N == 1e6)

# Plot R0 error, across various q values
err_qI_1 <- ggplot(to_plot |> filter(p_0I == 0.01), aes(y = r0_error, x = Configuration, lty = `true qI`, col = `true R0`)) +
  geom_boxplot() +
  scale_y_sqrt() + 
  ylab("R0 error") + 
  theme_minimal()

# Plot R0 error, across various q values
err_qI_2 <- ggplot(to_plot |> filter(p_0I == 0.01, !(Configuration %in% c("bT", "bT_gF"))), aes(y = epsilon_qI, x = Configuration,  lty = `true qI`, col = `true R0`)) +
  geom_boxplot() +
  scale_y_sqrt() + 
  ylab("qI error") + 
  theme_minimal()

ggarrange(err_qI_1, err_qI_2, common.legend = T, labels = "AUTO", widths = c(1.3, 1)) |>
  ggsave(filename = "Simulations/figures/q_I.pdf", width = 10, height = 5)

# # Plot R0 error, across various p_0I values
# ggplot(to_plot, aes(y = r0_error, x = Configuration, lty = as.factor(p_0I))) +
#   geom_boxplot() +
#   scale_y_sqrt() + 
#   ylab("R₀ error")


# cusum in function of N and T
# Plot R0 error
to_plot <- edited %>% 
  filter(q_I == 0.11, p_0I == 0.01)
cus_N <- ggplot(to_plot, aes(y = max_cusum, x = Configuration, col = N)) +
  geom_boxplot() +
  scale_y_sqrt() +
  ylab("Test statistic")


pickle_data <- pd$read_pickle("Simulations/outputs/4_control_T_outputs.pkl")
tot_res <- tibble(pickle_data)
# Unnest cp_est column and create a detected flag
to_plot <- tot_res |> mutate(
  Configuration = factor(configuration, levels = c("bT", "bT_gF", "bT_gF_qIF", "bT_gF_pIF_qIF")),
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

cus_T <- ggplot(to_plot, aes(y = max_cusum, x = Configuration, lty = `T`)) +
  geom_boxplot() +
  scale_y_sqrt() +
  ylab("Test statistic")

ggarrange(cus_N + theme_minimal(), cus_T+ theme_minimal(), nrow = 2, align = "v", labels = "AUTO") |> 
  ggsave(filename = "Simulations/figures/cusum_control.pdf", width = 10, height = 8)



### part 2 - single change in beta ###
library(reticulate)
library(ggpubr)
library(tidyverse)

use_python(".venv/bin/python")
pd <- import("pandas")
pickle_data <- pd$read_pickle("Simulations/outputs/2_single_outputs.pkl")
# cp_est holds numpy arrays, which reticulate turns into 1-d R arrays; dplyr's if_else rejects those
tot_res <- tibble(pickle_data) |> mutate(cp_est = map(cp_est, as.vector))

# Unnest cp_est column and create a detected flag
tot_res_long <- tot_res %>%
  unnest(cp_est) %>%
  mutate(detected = if_else(cp_est > 0, "true", "false"),
         Configuration = factor(configuration, levels = c("bT", "bT_gF", "bT_gF_qIF", "bT_gF_pIF_qIF")),
         cpts = unlist(cpts),
         max_cusum = map_dbl(cusum, max),
         true_cusum = map2_dbl(cusum, cpts, \(x, cp) x[cp])
  )

# create a cusum plot over N, for a fixed delta_b1 case
ggplot(tot_res_long %>% filter(Configuration == "bT"), aes(x = as.factor(N), y = max_cusum)) +
  geom_violin() +
  facet_grid(cpts~delta_b1) +
  theme_minimal() +
  theme(legend.position = "top")

# create a cusum plot over N, for a fixed delta_b1 case
ggplot(tot_res_long %>% filter(Configuration == "bT"), aes(x = as.factor(N), y = true_cusum)) +
  geom_violin() +
  facet_grid(cpts~delta_b1) +
  theme_minimal() +
  theme(legend.position = "top")

# provide a similar summary table of the plot above
summary_table <- tot_res_long %>%
  group_by(Configuration, N, delta_b1, cpts) %>%
  summarise(
    mean_max_cusum = mean(max_cusum, na.rm = TRUE),
    sd_max_cusum = sd(max_cusum, na.rm = TRUE),
    mean_true_cusum = mean(true_cusum, na.rm = TRUE),
    sd_true_cusum = sd(true_cusum, na.rm = TRUE),
    detection_rate = mean(detected == "true", na.rm = TRUE)
  ) %>%
  arrange(Configuration, N, delta_b1, cpts)
summary_table |> filter(delta_b1 == 0.05, cpts == 25)

# Create the histogram plot for localisation (show frequency instead of count)
hist_plot_one_change <- ggplot(tot_res_long |> filter(Configuration == "bT", delta_b1 < 0.1, delta_b1 > -0.1), aes(x = cp_est, fill = detected)) +
  geom_histogram(binwidth = 1) +
  labs(x = "Estimated Changepoints",
       y = "Count") +
  facet_grid(cpts + N ~ delta_b1) +
  xlim(-2, 100) +
  theme_minimal() +
  theme(legend.position = "top")

hist_plot_one_change |> ggsave(filename = "Simulations/figures/hist_one_change.pdf", width = 10, height = 9)

# Extract R0 errors pre- and post-change for single change in beta
r0_error_long <- tot_res %>%
  mutate(
    # True values
    r0_true_pre = beta / gamma,
    r0_true_post = (beta+delta_b1) / gamma,
    # Estimated values (if detected)
    r0_est_pre = map_dbl(est_model_p, ~ .x$beta[1] / .x$gamma),
    r0_est_post = map_dbl(est_model_p, ~ .x$beta[2] / .x$gamma),
    # Errors
    r0_error_pre = abs(r0_true_pre - r0_est_pre),
    r0_error_post = abs(r0_true_post - r0_est_post),
    detected = if_else(cp_est > 0, "true", "false"),
    cpts = unlist(cpts)
  ) %>%
  select(configuration, N, delta_b1, detected, cpts, r0_error_pre, r0_error_post) %>%
  pivot_longer(cols = c(r0_error_pre, r0_error_post),
               names_to = "segment", values_to = "r0_error") %>%
  mutate(segment = recode_factor(segment, r0_error_pre = "Pre", r0_error_post = "Post"))

# Plot R0 error before and after change
error_one_change <- ggplot(r0_error_long %>% filter(configuration == "bT",  detected == "true", abs(delta_b1) < .1), 
       aes(y = r0_error, x = segment, fill = as.factor(N))) +
  geom_boxplot() +
  scale_fill_manual(values = c("#9ECAE1", "#FDAE6B")) +
  facet_grid(. ~ delta_b1 + N) +
  xlab("Segment") +
  ylab("R0 error") +
  scale_y_sqrt() +
  theme_minimal() +
  theme(legend.position = "none")

error_one_change |> ggsave(filename = "Simulations/figures/error_one_change.pdf", width = 10, height = 5)


# part 3 multiple-changes in beta
pickle_data <- pd$read_pickle("Simulations/outputs/3_multiple_outputs.pkl")
tot_res <- tibble(pickle_data)

# Unnest cp_est column and create a detected flag. cp_est is -1 when nothing is detected, so each
# replicate gets one entry at -1 per missed change (2 minus the number detected, at least 0):
# the red bar counts missed changes, as the caption of the figure says
tot_res_long <- tot_res %>%
  mutate(cp_est = map(cp_est, \(cp) {
    found <- cp[cp > 0]
    c(found, rep(-1, max(0, 2 - length(found))))
  })) %>%
  unnest(cp_est) %>%
  mutate(detected = if_else(cp_est > 0, "true", "false"),
         configuration = factor(configuration, levels = c("bT", "bT_gF", "bT_gF_qIF", "bT_gF_pIF_qIF")),
  )

# Create the histogram plot with facets based on configuration, N, delta_b1, and delta_b2.
hist_plot_two_changes <- ggplot(tot_res_long |>  filter(configuration == "bT"), aes(x = cp_est, fill = detected)) +
  geom_histogram(binwidth = 1) +
  labs(x = "Estimated Changepoints",
       y = "Count") +
  facet_grid(N ~ delta_b1 + delta_b2) + 
  theme_minimal() +
  xlim(-2, 100) +
  theme(legend.position = "top")

hist_plot_two_changes  |> ggsave(filename = "Simulations/figures/hist_two_changes.pdf", width = 10, height = 9)
