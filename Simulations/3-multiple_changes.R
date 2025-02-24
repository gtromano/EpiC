## Parallel settings ##
library(parallel)
CORES <- 30
options(mc.cores = CORES)  # Set the number of cores for mclapply

## R libraries ##
library(purrr)
library(dplyr)
library(tidyr)

### Run one scenario ###
run_one_scenario <- function(reps, beta, gamma, delta_b1, delta_b2, delta_g1, delta_g2, cpts, p_0I, p_0R, q_S, q_I, q_R, N) {
  
  # Import Python modules and helper functions
  source("Simulations/0-pyimports_and_tools.R")
  
  load("Simulations/tresholds.RData")
  
  # Generate data
  my_data <- generate_SIR_data(gamma = c(gamma, gamma + delta_g1,  gamma + delta_g1 + delta_g2), beta = c(beta, beta + delta_b1, beta + delta_b1 + delta_b2),
                               p_0I = p_0I, p_0R = p_0R,
                               q_S = q_S, q_I = q_I, q_R = q_R,
                               N = N, T = 200, cpts = cpts)
  
  # Define a lambda for a single change scenario
  run_single_change <- function(parameter_guidance, thres, learning_rate, n_grad_steps) {
    
      out <- epic(
        y = my_data[[2]],
        N = N,
        Model = SIR,
        parameter_guidance = parameter_guidance,
        thres = thres,
        win_size = 40L,
        likelihood = function() PAL(optimizer = function() Adam(learning_rate = learning_rate), n_grad_steps = n_grad_steps),
        verbose=TRUE
      )
    
    if (length(out[[1]]) == 0) {
      out[[1]] <- -1
    } else {
      out[[1]] <- out[[1]]$numpy()
    }
    
    
    return(out)
  }
  # Make run_single_change robust
  run_single_change <- safely(run_single_change)  

  # Run the lambda function for various configurations
  bT <- run_single_change(
    list(p_0I = p_0I, p_0R = p_0R,
         q_S = q_S, q_I = q_I, q_R = q_R,
         gamma = gamma, beta = TRUE),
    thres = thresholds["bT"],
    learning_rate = 0.01,
    n_grad_steps = 2000
  ) |> list()
  
  bT_gF <- run_single_change(
    list(p_0I = p_0I, p_0R = p_0R,
         q_S = q_S, q_I = q_I, q_R = q_R,
         gamma = FALSE, beta = TRUE),
    thres = thresholds["bT_gF"],
    learning_rate = 0.01,
    n_grad_steps = 3000
  ) |> list()
  
  bT_gF_qIF <- run_single_change(
    list(p_0I = p_0I, p_0R = p_0R,
         q_S = q_S, q_I = FALSE, q_R = q_R,
         gamma = FALSE, beta = TRUE),
    thres = thresholds["bT_gF_qIF"],
    learning_rate = 0.015,
    n_grad_steps = 8000
  ) |> list()
  
  bT_gF_pIF_qIF <- run_single_change(
    list(p_0I = FALSE, p_0R = p_0R,
         q_S = q_S, q_I = FALSE, q_R = q_R,
         gamma = FALSE, beta = TRUE),
    thres = thresholds["bT_gF_pIF_qIF"],     
    learning_rate = 0.05,
    n_grad_steps = 10000
  ) |> list()
  
  # Store the results in a tibble
  out <- tibble(
      reps = reps,
      beta = beta,
      gamma = gamma,
      p_0I = p_0I, p_0R = p_0R,
      q_S = q_S, q_I = q_I, q_R = q_R,
      N = N,
      cpts = list(cpts),
      delta_b1 = delta_b1,
      delta_b2 = delta_b2, 
      delta_g1 = delta_g1,
      delta_g2 = delta_g2,
      y = list(my_data),
      bT = bT,
      bT_gF = bT_gF,
      bT_gF_qIF = bT_gF_qIF,
      bT_gF_pIF_qIF = bT_gF_pIF_qIF
  ) |> 
    pivot_longer(
      cols = -c(reps:y),  # Exclude all columns from `reps` to `y`
      names_to = "configuration",
      values_to = "output"
    )

  # Format and return the results
  out_formatted <- out %>% mutate(
    y_m = map(y, \(.x) convert_data_to_R(.x)),
    cp_est = output |> map_if(\(o) is.null(o$error), \(o) o[[1]][[1]]),
    est_model_p = output |> map_if(\(o) is.null(o$error), \(o) o[[1]][[2]]$export_final_parameters())
  ) |> select(-y, -output)
  
  bT = NULL
  bT_gF = NULL
  bT_gF_qIF = NULL
  bT_gF_pIF_qIF = NULL
  out <- tibble()
  
  return(out_formatted)
}



REPS <- 30
source("Simulations/createSimTibble.R")

heights <- c(0.01, 0.03, 0.05)

sims_table <- generateTable(
  reps = REPS,
  combinedGrid = list(
    beta = rep(0.2, 9),
    gamma = rep(0.2 / 1.5, 9),
    delta_b1 = c(heights, heights, -heights),
    delta_b2 = c(heights, -heights, heights)
  ),
  grid = list(N = c(1e5, 1e6)),
  changeParams = list(delta_g1 = 0, delta_g2 = 0),
  defaultValues = list(
    cpts = list(c(25, 75)),
    p_0I = 0.01,
    p_0R = 0.0,
    q_I = 0.1,
    q_S = 0.0,
    q_R = 0.0
  )
)



safe_run_one_scenario <- possibly(
  run_one_scenario,
  otherwise = tibble(reps = NA, beta = NA, gamma = NA,
                     p_0I = NA, p_0R = NA, q_S = NA, q_I = NA, q_R = NA, N = NA,
                     cpts = NA, delta_b1 = NA, delta_b2 = NA, delta_g1 = NA, delta_g2 = NA,
                     configuration = NA, y_m = NA, cp_est = NA, est_model_p = NA)
)


# # Use mclapply to run simulations in parallel
tot_res <- mclapply(seq_len(nrow(sims_table)), function(i) {
  print(paste0("Starting simulation ", i)) # Update progress
  params <- sims_table[i, ]
  safe_run_one_scenario(
    reps = params$reps, beta = params$beta, gamma = params$gamma,
    delta_g1 = params$delta_g1, delta_g2 = params$delta_g2, delta_b1 = params$delta_b1, delta_b2 = params$delta_b2,
    cpts = params$cpts[[1]],
    p_0I = params$p_0I, p_0R = params$p_0R, q_S = params$q_S,
    q_I = params$q_I, q_R = params$q_R, N = params$N
  )
}, mc.cores = CORES, mc.preschedule = FALSE)

# Save the results
file <- "Simulations/run_server_bkp.RData"
save(tot_res, file = file)

# Combine results and filter out any failed runs
tot_res <- tot_res |> list_rbind() |> filter(!is.na(reps))

file <- "Simulations/run_1_betamultiplechange_server.RData"
save(tot_res, file = file)


### performing a re-run to solve the issues of the non-delivered cores #####
# Assuming tot_res_grouped is the first dataset you showed:
tot_res_grouped <- tot_res |> 
  group_by(reps, N, delta_b1, delta_b2, cpts) |> 
  summarise(n(), .groups = "drop")

# Perform the anti_join to find rows in sims_table not in tot_res_grouped
non_matching_rows <- sims_table %>%
  anti_join(tot_res_grouped, by = c("reps", "N", "delta_b1", "delta_b2", "cpts"))

runs_left <- 5

while(nrow(non_matching_rows) != 0 && runs_left > 0) {
  
  # View the result
  # # Use mclapply to run simulations in parallel
  tot_res_second <- mclapply(seq_len(nrow(non_matching_rows)),  function(i) {
    print(paste0("Starting simulation ", i)) # Update progress
    params <- sims_table[i, ]
    safe_run_one_scenario(
      reps = params$reps, beta = params$beta, gamma = params$gamma,
      delta_g1 = params$delta_g1, delta_g2 = params$delta_g2, delta_b1 = params$delta_b1, delta_b2 = params$delta_b2,
      cpts = params$cpts[[1]],
      p_0I = params$p_0I, p_0R = params$p_0R, q_S = params$q_S,
      q_I = params$q_I, q_R = params$q_R, N = params$N
    )
  }, mc.cores = CORES, mc.preschedule = FALSE)
  tot_res_second <- tot_res_second |> list_rbind() |> filter(!is.na(reps))
  
  runs_left <- runs_left - 1
  
  tot_res <- rbind(tot_res, tot_res_second)
  
  save(tot_res, file = file)
  
  tot_res_grouped <- tot_res |> 
    group_by(reps, N, delta_b1, delta_b2, cpts) |> 
    summarise(n(), .groups = "drop")
  
  # Perform the anti_join to find rows in sims_table not in tot_res_grouped
  non_matching_rows <- sims_table %>%
    anti_join(tot_res_grouped, by = c("reps", "N", "delta_b1", "delta_b2", "cpts"))
  
}



##### ANALYSIS ######


library(tidyverse)
library(plotly)
library(gridExtra)

load(file)



library(tidyverse)
library(cowplot)

# Unnest cp_est column and create a detected flag
tot_res_long <- tot_res %>%
  unnest(cp_est) %>%
  mutate(detected = cp_est > 0)

# Create the histogram plot with facets based on configuration, N, delta_b1, and delta_b2.
hist_plot <- ggplot(tot_res_long, aes(x = cp_est, fill = detected)) +
  geom_histogram(binwidth = 1, alpha = 0.7, position = "dodge") +
  labs(x = "Estimated Changepoints",
       y = "Count") +
  facet_grid(configuration + N ~ delta_b1 + delta_b2) + 
  theme_minimal()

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