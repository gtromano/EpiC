## Parallel settings ##
library(parallel)
CORES <- 30
options(mc.cores = CORES)  # Set the number of cores for mclapply

## R libraries ##
library(purrr)
library(dplyr)
library(tidyr)

### Run one scenario ###
run_one_scenario <- function(reps, beta, gamma, delta_b, delta_g, cpts, p_0I, p_0R, q_S, q_I, q_R, N) {
  
  # Import Python modules and helper functions
  source("Simulations/0-pyimports_and_tools.R")
  
  load("Simulations/tresholds.RData")
  
  # Generate data
  my_data <- generate_SIR_data(gamma = c(gamma, gamma + delta_g), beta = c(beta, beta + delta_b),
                               p_0I = p_0I, p_0R = p_0R,
                               q_S = q_S, q_I = q_I, q_R = q_R,
                               N = N, T = 200, cpts = cpts)
  
  # Define a lambda for a single change scenario
  run_single_change <- function(parameter_guidance, thres, learning_rate, n_grad_steps) {
    
    max_runs_left <- 3
    while (max_runs_left >= 1) {
      out <- epic_single_change(
        y = my_data[[2]],
        N = N,
        Model = SIR,
        parameter_guidance = parameter_guidance,
        thres = thres,
        likelihood = function() PAL(optimizer = function() Adam(learning_rate = learning_rate), n_grad_steps = n_grad_steps)
      )
      cusum <- out[[3]]$numpy()
      
      if (min(cusum) < -3) {
        n_grad_steps <- n_grad_steps * 2
        max_runs_left <- max_runs_left - 1
      } else {
        max_runs_left <- 0
      }
    }

    if (length(out[[1]]) == 0) {
      out[[1]] <- -1
    } else {
      out[[1]] <- out[[1]]$numpy()[[1]]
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
    cpts = cpts,
    delta_b = delta_b, 
    delta_g = delta_g,
    y = list(my_data),
    bT = bT,
    bT_gF = bT_gF,
    bT_gF_qIF = bT_gF_qIF,
    bT_gF_pIF_qIF = bT_gF_pIF_qIF
  ) |> 
    pivot_longer(names_to = "configuration", values_to = "output", -c(reps, beta, gamma, p_0I, p_0R, q_S, q_I, q_R, N, cpts, delta_b, delta_g, y))
  
  # Format and return the results
  out_formatted <- out %>% mutate(
    y_m = map(y, \(.x) convert_data_to_R(.x)),
    cusum = output |> map_if(\(o) is.null(o$error), \(o) o[[1]][[3]]$numpy()),
    cp_est = output |> map_if(\(o) is.null(o$error), \(o) o[[1]][[1]]),
    est_model_p = output |> map_if(\(o) is.null(o$error), \(o) o[[1]][[2]]$export_final_parameters()),
    loss_history = output |> map_if(\(o) is.null(o$error), \(o) o[[1]][[4]]$numpy()),
    param_history = output |> map_if(\(o) is.null(o$error), \(o) o[[1]][[5]]) |> map(\(p) p[[1]]$numpy())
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

sims_table <- generateTable(
  reps = REPS,
  combinedGrid = list(
    beta = list(0.2),
    gamma = list(0.2 / 1.5)
  ),
  grid = list(N = c(1e5, 1e6)),
  changeParams = list(delta_b = c(-0.1, -0.05, -0.03, -0.01, 0.01, 0.03, 0.05, 0.1), delta_g = 0, cpts = c(25, 75)),
  defaultValues = list(
    p_0I = 0.01,
    p_0R = 0.0,
    q_I = 0.1,
    q_S = 0.0,
    q_R = 0.0
  )
)




# Make the function robust to errors using possibly()
safe_run_one_scenario <- possibly(run_one_scenario, otherwise = tibble(
  reps = NA, beta = NA, gamma = NA, p_0I = NA, p_0R = NA, q_S = NA, q_I = NA, q_R = NA, N = NA, configuration = NA, y_m = NA, cusum = NA, est_model_p = NA
))

# # Use mclapply to run simulations in parallel
tot_res <- mclapply(seq_len(nrow(sims_table)), function(i) {
  print(paste0("Starting simulation ", i)) # Update progress
  params <- sims_table[i, ]
  safe_run_one_scenario(
    reps = params$reps, beta = params$beta, gamma = params$gamma,
    delta_g = params$delta_g, delta_b = params$delta_b, cpts = params$cpts,
    p_0I = params$p_0I, p_0R = params$p_0R, q_S = params$q_S,
    q_I = params$q_I, q_R = params$q_R, N = params$N
  )
}, mc.cores = CORES, mc.preschedule = FALSE)

# Save the results
file <- "Simulations/run_server_bkp.RData"
save(tot_res, file = file)

# Combine results and filter out any failed runs
tot_res <- tot_res |> list_rbind() |> filter(!is.na(reps))

file <- "Simulations/run_3_betachange_server.RData"
save(tot_res, file = file)


### performing a re-run to solve the issues of the non-delivered cores #####
# Assuming tot_res_grouped is the first dataset you showed:
tot_res_grouped <- tot_res |> 
  group_by(reps, N, delta_b, cpts) |> 
  summarise(n(), .groups = "drop")

# Perform the anti_join to find rows in sims_table not in tot_res_grouped
non_matching_rows <- sims_table %>%
  anti_join(tot_res_grouped, by = c("reps", "N", "delta_b", "cpts"))

runs_left <- 5

while(nrow(non_matching_rows) != 0 && runs_left > 0) {
  
  # View the result
  # # Use mclapply to run simulations in parallel
  tot_res_second <- mclapply(seq_len(nrow(non_matching_rows)), function(i) {
    print(paste0("Starting simulation ", i)) # Update progress
    params <- non_matching_rows[i, ]
    safe_run_one_scenario(
      reps = params$reps, beta = params$beta, gamma = params$gamma,
      delta_g = params$delta_g, delta_b = params$delta_b, cpts = params$cpts,
      p_0I = params$p_0I, p_0R = params$p_0R, q_S = params$q_S,
      q_I = params$q_I, q_R = params$q_R, N = params$N
    )
  }, mc.cores = CORES, mc.preschedule = FALSE)
  
  tot_res_second <- tot_res_second |> list_rbind() |> filter(!is.na(reps))
  
  runs_left <- runs_left - 1
  
  tot_res <- rbind(tot_res, tot_res_second)
  
  save(tot_res, file = file)
  
  # Assuming tot_res_grouped is the first dataset you showed:
  tot_res_grouped <- tot_res |> 
    group_by(reps, N, delta_b, cpts) |> 
    summarise(n(), .groups = "drop")
  
  # Perform the anti_join to find rows in sims_table not in tot_res_grouped
  non_matching_rows <- sims_table %>%
    anti_join(tot_res_grouped, by = c("reps", "N", "delta_b", "cpts"))
  
}

########################




library(tidyverse)
library(plotly)
library(gridExtra)

load(file)



tot_res <- tot_res |>
  mutate(cp_est = unlist(cp_est),
         detected = if_else(cp_est > 0, "True", "False"))



ggplot(tot_res |> filter(cpts == 75),
       aes(x = cp_est, fill = detected)) + 
  geom_histogram() + 
  facet_grid(N + configuration ~ delta_b) + 
  theme_minimal()




par(mfrow = c(5, 4))

weird_estimates <- tot_res |> filter(cpts == 25, detected == "True", cp_est > 50)

for(i in 1:nrow(weird_estimates)) {
  s <- weird_estimates[i, ]
  plot(s$cusum |> unlist(), main = "real cpt = 25", type = "l")
  abline(v = which.max(s$cusum |> unlist()))
}

weird_estimates <- tot_res |> filter(cpts == 75, detected == "True", cp_est < 50)

for(i in 1:nrow(weird_estimates)) {
  s <- weird_estimates[i, ]
  plot(s$cusum |> unlist(), main = "real cpt = 75", type = "l")
  abline(v = which.max(s$cusum |> unlist()))
}

library(ggplot2)
library(plotly)
library(tidyr)

i <- 3

p1 <- with(weird_estimates[i, ], {
  ggplot(data.frame(x = seq_along(y_m[[1]]), y = y_m[[1]])) +
    geom_point(aes(x = x, y = y)) +
    ggtitle("Plot 1: y_m")
}) |> ggplotly()

p2 <- with(weird_estimates[i, ], {
  ggplot(data.frame(x = seq_along(cusum[[1]]), y = cusum[[1]])) +
    geom_point(aes(x = x, y = y)) +
    ggtitle("Plot 2: cusum")
}) |> ggplotly()

p3 <- with(weird_estimates[i, ], {
  print(dim(loss_history[[1]]))  # Debugging
  
  # Create a dataframe with losses from columns 35, 1, and 200
  loss_df <- data.frame(
    x = seq_along(loss_history[[1]][, 1]),  # Common x-axis
    loss_35 = loss_history[[1]][, 35],
    loss_1 = loss_history[[1]][, 1],
    loss_200 = loss_history[[1]][, 200]
  )
  
  # Convert to long format for ggplot
  loss_long <- tidyr::pivot_longer(loss_df, cols = c(loss_35, loss_1, loss_200),
                                   names_to = "Loss_Type", values_to = "Loss_Value")
  
  ggplot(loss_long, aes(x = x, y = Loss_Value, color = Loss_Type)) +
    geom_point() +
    ggtitle("Plot 3: Loss History for Splits 35, 1, and 200")
}) |> ggplotly()

# Arrange interactively using subplot
subplot(p1, p2, p3, nrows = 3, shareX = FALSE)


edited <- tot_res

edited <- edited |> mutate(max_cusum = map_dbl(cusum, max))


par(mfrow = c(1,1))

zoom <- edited |> filter(
  configuration == "bT")

mean(zoom$max_cusum > 10) # 0.92

zoom <- edited |> filter(
  configuration == "bT", cpts == 75)

mean(zoom$max_cusum > 10) # 0.92

hist(zoom$cp_est[zoom$max_cusum > 10] - 75, breaks = 100)

which.min(zoom$cp_est[zoom$max_cusum > 10])

# false positive at the beginning
plot(zoom$cusum[zoom$max_cusum > 10][[226]])

# -0.10 -0.05 -0.03 -0.01  0.01  0.03  0.05  0.10
zoom <- edited |> filter(
  configuration == "bT",
  delta_b == -0.1)
mean(zoom$max_cusum > 10) # 1

zoom <- edited |> filter(
  configuration == "bT",
  delta_b == 0.1)
mean(zoom$max_cusum > 10) # 1

zoom <- edited |> filter(
  configuration == "bT",
  delta_b == -0.05)
mean(zoom$max_cusum > 10) # 1

zoom <- edited |> filter(
  configuration == "bT",
  delta_b == 0.05)
mean(zoom$max_cusum > 10) # 1

zoom <- edited |> filter(
  configuration == "bT",
  delta_b == -0.03)
mean(zoom$max_cusum > 10) # 1

zoom <- edited |> filter(
  configuration == "bT",
  delta_b == 0.03)
mean(zoom$max_cusum > 10) # 1

zoom <- edited |> filter(
  configuration == "bT",
  delta_b == -0.01)
mean(zoom$max_cusum > 10) # 0.675

zoom <- edited |> filter(
  configuration == "bT",
  delta_b == 0.01)
mean(zoom$max_cusum > 10) # 0.6916667

zoom <- zoom |> arrange(max_cusum)

i <- 40
plot(zoom$cusum[[i]])

# everything looks normal
zoom$beta
zoom$delta_b
zoom$est_model_p[[i]]$beta



zoom <- edited |> filter(
  configuration == "bT_gF")

mean(zoom$max_cusum > 10) # 0.89

zoom <- edited |> filter(
  configuration == "bT_gF", cpts == 75)

mean(zoom$max_cusum > 10) # 0.85

hist(zoom$cp_est[zoom$max_cusum > 10] - 75, breaks = 100)

which.min(zoom$cp_est[zoom$max_cusum > 10])

# false positive at the beginning
plot(zoom$cusum[zoom$max_cusum > 10][[214]])

# -0.10 -0.05 -0.03 -0.01  0.01  0.03  0.05  0.10
zoom <- edited |> filter(
  configuration == "bT_gF",
  delta_b == -0.1)
mean(zoom$max_cusum > 10) # 1

zoom <- edited |> filter(
  configuration == "bT_gF",
  delta_b == 0.1)
mean(zoom$max_cusum > 10) # 1

zoom <- edited |> filter(
  configuration == "bT_gF",
  delta_b == -0.05)
mean(zoom$max_cusum > 10) # 1

zoom <- edited |> filter(
  configuration == "bT_gF",
  delta_b == 0.05)
mean(zoom$max_cusum > 10) # 1

zoom <- edited |> filter(
  configuration == "bT_gF",
  delta_b == -0.03)
mean(zoom$max_cusum > 10) # 0.98

zoom <- edited |> filter(
  configuration == "bT",
  delta_b == 0.03)
mean(zoom$max_cusum > 10) # 1

zoom <- edited |> filter(
  configuration == "bT_gF",
  delta_b == -0.01)
mean(zoom$max_cusum > 10) # 0.525

zoom <- edited |> filter(
  configuration == "bT_gF",
  delta_b == 0.01)
mean(zoom$max_cusum > 10) # 0.6

zoom <- zoom |> arrange(max_cusum)

i <- 60
plot(zoom$cusum[[i]])

# results overall very similar, slightly worse as expected


zoom$beta[[i]]
zoom$delta_b[[i]]
zoom$est_model_p[[i]]$beta
zoom$cp_est[[i]]

zoom$gamma[[i]]
zoom$est_model_p[[i]]$gamma


zoom <- edited |> filter(
  configuration == "bT_gF_qIF")

mean(zoom$max_cusum > 10) # 0.88

zoom <- edited |> filter(
  configuration == "bT_gF_qIF", cpts == 75)

mean(zoom$max_cusum > 10) # 0.85

hist(zoom$cp_est[zoom$max_cusum > 10] - 75, breaks = 100)

which.min(zoom$cp_est[zoom$max_cusum > 10])

# false positive at the beginning
plot(zoom$cusum[zoom$max_cusum > 10][[207]])

which(zoom$cp_est[zoom$max_cusum > 10] < 40)

plot(zoom$cusum[zoom$max_cusum > 10][[212]])
zoom$est_model_p[zoom$max_cusum > 10][[212]]
zoom$loss_history[zoom$max_cusum > 10][[212]][, 75]
zoom$loss_history[zoom$max_cusum > 10][[212]][, 40]
zoom$loss_history[zoom$max_cusum > 10][[212]][, 200]

exp(zoom$param_history[zoom$max_cusum > 10][[212]][, 75, 1])
exp(zoom$param_history[zoom$max_cusum > 10][[212]][, 40, 1])
exp(zoom$param_history[zoom$max_cusum > 10][[212]][, 200, 1])

exp(zoom$param_history[zoom$max_cusum > 10][[212]][, 75, 2])
exp(zoom$param_history[zoom$max_cusum > 10][[212]][, 40, 2])


# -0.10 -0.05 -0.03 -0.01  0.01  0.03  0.05  0.10
zoom <- edited |> filter(
  configuration == "bT_gF_qIF",
  delta_b == -0.1)
mean(zoom$max_cusum > 10) # 1

zoom <- edited |> filter(
  configuration == "bT_gF_qIF",
  delta_b == 0.1)
mean(zoom$max_cusum > 10) # 1

zoom <- edited |> filter(
  configuration == "bT_gF_qIF",
  delta_b == -0.05)
mean(zoom$max_cusum > 10) # 1

zoom <- edited |> filter(
  configuration == "bT_gF_qIF",
  delta_b == 0.05)
mean(zoom$max_cusum > 10) # 1

zoom <- edited |> filter(
  configuration == "bT_gF_qIF",
  delta_b == -0.03)
mean(zoom$max_cusum > 10) # 0.98

zoom <- edited |> filter(
  configuration == "bT_gF_qIF",
  delta_b == 0.03)
mean(zoom$max_cusum > 10) # 0.99

zoom <- edited |> filter(
  configuration == "bT_gF_qIF",
  delta_b == -0.01)
mean(zoom$max_cusum > 10) # 0.508

zoom <- edited |> filter(
  configuration == "bT_gF_qIF",
  delta_b == 0.01)
mean(zoom$max_cusum > 10) # 0.58

zoom <- zoom |> arrange(max_cusum)

i <- 100
plot(zoom$cusum[[i]])

zoom$beta[[i]]
zoom$delta_b[[i]]
zoom$est_model_p[[i]]$beta
zoom$cp_est[[i]]

zoom$gamma[[i]]
zoom$est_model_p[[i]]$gamma

zoom$q_I[[i]]
zoom$est_model_p[[i]]$q_I



zoom <- edited |> filter(
  configuration == "bT_gF_pIF_qIF")

mean(zoom$max_cusum > 10) # 0.80

zoom <- edited |> filter(
  configuration == "bT_gF_pIF_qIF", cpts == 75)

mean(zoom$max_cusum > 10) # 0.73

hist(zoom$cp_est[zoom$max_cusum > 10] - 75, breaks = 100)

which.min(zoom$cp_est[zoom$max_cusum > 10])

# false positive at the beginning
plot(zoom$cusum[zoom$max_cusum > 10][[154]])

which(zoom$cp_est[zoom$max_cusum > 10] < 40)

cp <- 167
plot(zoom$cusum[zoom$max_cusum > 10][[cp]])
zoom$est_model_p[zoom$max_cusum > 10][[cp]]
zoom$loss_history[zoom$max_cusum > 10][[cp]][, 75]
zoom$loss_history[zoom$max_cusum > 10][[cp]][, 40]
zoom$loss_history[zoom$max_cusum > 10][[cp]][, 200]

exp(zoom$param_history[zoom$max_cusum > 10][[cp]][, 75, 1])
exp(zoom$param_history[zoom$max_cusum > 10][[cp]][, 40, 1])
exp(zoom$param_history[zoom$max_cusum > 10][[cp]][, 200, 1])

exp(zoom$param_history[zoom$max_cusum > 10][[cp]][, 75, 2])
exp(zoom$param_history[zoom$max_cusum > 10][[cp]][, 40, 2])


# -0.10 -0.05 -0.03 -0.01  0.01  0.03  0.05  0.10
zoom <- edited |> filter(
  configuration == "bT_gF_pIF_qIF",
  delta_b == -0.1)
mean(zoom$max_cusum > 10) # 1

zoom <- edited |> filter(
  configuration == "bT_gF_pIF_qIF",
  delta_b == 0.1)
mean(zoom$max_cusum > 10) # 1

zoom <- edited |> filter(
  configuration == "bT_gF_pIF_qIF",
  delta_b == -0.05)
mean(zoom$max_cusum > 10) # 0.89

zoom <- edited |> filter(
  configuration == "bT_gF_pIF_qIF",
  delta_b == 0.05)
mean(zoom$max_cusum > 10) # 1

zoom <- edited |> filter(
  configuration == "bT_gF_pIF_qIF",
  delta_b == -0.03)
mean(zoom$max_cusum > 10) # 0.8

zoom <- edited |> filter(
  configuration == "bT_gF_pIF_qIF",
  delta_b == 0.03)
mean(zoom$max_cusum > 10) # 0.93

zoom <- edited |> filter(
  configuration == "bT_gF_pIF_qIF",
  delta_b == -0.01)
mean(zoom$max_cusum > 10) # 0.35

zoom <- edited |> filter(
  configuration == "bT_gF_pIF_qIF",
  delta_b == 0.01)
mean(zoom$max_cusum > 10) # 0.45

zoom <- zoom |> arrange(max_cusum)

for(i in seq(1, 120, 10))
plot(zoom$cusum[[i]], main = i)


zoom <- zoom |> mutate(largeCusumValues = map_dbl(cusum, function(x) sum(x > 30)))

zoom$largeCusumValues

plot(zoom$cusum[[70]])
sum(zoom$largeCusumValues > 30)

i <- 120

zoom$beta[[i]]
zoom$delta_b[[i]]
zoom$est_model_p[[i]]$beta
zoom$cp_est[[i]]

zoom$gamma[[i]]
zoom$est_model_p[[i]]$gamma

zoom$q_I[[i]]
zoom$est_model_p[[i]]$q_I

zoom$p_0I[[i]]
zoom$est_model_p[[i]]$p_0I

