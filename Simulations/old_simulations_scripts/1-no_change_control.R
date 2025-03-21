## Parallel settings ##
library(parallel)
CORES <- 30
options(mc.cores = CORES)  # Set the number of cores for mclapply

## R libraries ##
library(purrr)
library(dplyr)
library(tidyr)

### Run one scenario ###
# The function remains largely unchanged, but ensure it is robust for parallel processing
run_one_scenario <- function(reps, beta, gamma, p_0I, p_0R, q_S, q_I, q_R, N) {
  
  # Import Python modules and helper functions
  source("Simulations/0-pyimports_and_tools.R")
  
  # Generate data
  my_data <- generate_SIR_data(gamma = c(gamma, gamma), beta = c(beta, beta),
                               p_0I = p_0I, p_0R = p_0R,
                               q_S = q_S, q_I = q_I, q_R = q_R,
                               N = N, T = 200)
  
  # Define a lambda for a single change scenario
  run_single_change <- function(parameter_guidance, learning_rate, n_grad_steps) {
    max_runs_left <- 3
    while (max_runs_left >= 1) {
      out <- epic_single_change(
        y = my_data[[2]],
        N = N,
        Model = SIR,
        parameter_guidance = parameter_guidance,
        thres = Inf,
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
    return(out)
  }
  # Make run_single_change robust
  run_single_change <- safely(run_single_change)
  
  # Run the lambda function for various configurations
  bT <- run_single_change(
    list(p_0I = p_0I, p_0R = p_0R,
         q_S = q_S, q_I = q_I, q_R = q_R,
         gamma = gamma, beta = TRUE),
    learning_rate = 0.01,
    n_grad_steps = 2000
  ) |> list()
  
  bT_gF <- run_single_change(
    list(p_0I = p_0I, p_0R = p_0R,
         q_S = q_S, q_I = q_I, q_R = q_R,
         gamma = FALSE, beta = TRUE),
    learning_rate = 0.01,
    n_grad_steps = 3000
  ) |> list()
  
  bT_gF_qIF <- run_single_change(
    list(p_0I = p_0I, p_0R = p_0R,
         q_S = q_S, q_I = FALSE, q_R = q_R,
         gamma = FALSE, beta = TRUE),
    learning_rate = 0.015,
    n_grad_steps = 8000
  ) |> list()
  
  bT_gF_pIF_qIF <- run_single_change(
    list(p_0I = FALSE, p_0R = p_0R,
         q_S = q_S, q_I = FALSE, q_R = q_R,
         gamma = FALSE, beta = TRUE),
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
    y = list(my_data),
    bT = bT,
    bT_gF = bT_gF,
    bT_gF_qIF = bT_gF_qIF,
    bT_gF_pIF_qIF = bT_gF_pIF_qIF
  ) |> 
    pivot_longer(names_to = "configuration", values_to = "output", -c(reps, beta, gamma, p_0I, p_0R, q_S, q_I, q_R, N, y))
  
  # Format and return the results
  out_formatted <- out %>% mutate(
    y_m = map(y, \(.x) convert_data_to_R(.x)),
    cusum = output |> map_if(\(o) is.null(o$error), \(o) o[[1]][[3]]$numpy()),
    est_model_p = output |> map_if(\(o) is.null(o$error), \(o) o[[1]][[2]]$export_final_parameters()),
    loss_history = output |> map_if(\(o) is.null(o$error), \(o) o[[1]][[4]]$numpy()),
    param_history = output |> map_if(\(o) is.null(o$error), \(o) o[[1]][[5]]) |> map(\(p) p[[1]]$numpy())
  ) |> select(-y, -output)
  

  # hacky fix to try to see if the tensorflow objects are deleted
  bT = NULL
  bT_gF = NULL
  bT_gF_qIF = NULL
  bT_gF_pIF_qIF = NULL
  out <- tibble()

  return(out_formatted)
}

REPS <- 10
source("Simulations/old_simulations_scripts/createSimTibble.R")


sims_table <- rbind(
  generateTable(
    reps = REPS,
    combinedGrid = list(
      beta = list(0.2, 0.1, 0.2, 0.3, 0.2),
      gamma = list(0.2 / 1, 0.1 / 1.5, 0.2 / 1.5, 0.3 / 1.5, 0.2 / 2)
    ),
    grid = list(N = c(1e4, 1e5, 1e7)),
    defaultValues = list(
      p_0I = 0.01,
      p_0R = 0.0,
      q_S = 0.0,
      q_I = 0.1,
      q_R = 0.0
    )
  ),
  generateTable(
    reps = REPS,
    combinedGrid = list(
      beta = list(0.2, 0.1, 0.2, 0.3, 0.2),
      gamma = list(0.2 / 1, 0.1 / 1.5, 0.2 / 1.5, 0.3 / 1.5, 0.2 / 2)
    ),
    grid = list(p_0I = list(0.01, 0.1)),
    defaultValues = list(
      p_0R = 0.0,
      q_S = 0.0,
      q_I = 0.1,
      q_R = 0.0,
      N = 1e6
    )
  ),
  generateTable(
    reps = REPS,
    combinedGrid = list(
      beta = list(0.2, 0.1, 0.2, 0.3, 0.2),
      gamma = list(0.2 / 1, 0.1 / 1.5, 0.2 / 1.5, 0.3 / 1.5, 0.2 / 2)
    ),
    grid = list(q_I = list(0.05, 0.1, 0.2, 0.5)),
    defaultValues = list(
      p_0I = 0.01,
      p_0R = 0.0,
      q_S = 0.0,
      q_R = 0.0,
      N = 1e6
    )
  )
)


#### Running the simulation ####

# Make the function robust to errors using possibly()
safe_run_one_scenario <- possibly(run_one_scenario, otherwise = tibble(
  reps = NA, beta = NA, gamma = NA, p_0I = NA, p_0R = NA, q_S = NA, q_I = NA, q_R = NA, N = NA, configuration = NA, y_m = NA, cusum = NA, est_model_p = NA
))

# Use mclapply to run simulations in parallel
tot_res <- mclapply(seq_len(nrow(sims_table)), function(i) {
  params <- sims_table[i, ]
  safe_run_one_scenario(
    reps = params$reps, beta = params$beta, gamma = params$gamma,
    p_0I = params$p_0I, p_0R = params$p_0R, q_S = params$q_S,
    q_I = params$q_I, q_R = params$q_R, N = params$N
  )
}, mc.cores = CORES, mc.preschedule = FALSE)

# Save the results
file <- "Simulations/run_server_bkp.RData"
save(tot_res, file = file)

# Combine results and filter out any failed runs
tot_res <- tot_res |> list_rbind() |> filter(!is.na(reps))

file <- "Simulations/run_3_variable_server.RData"
save(tot_res, file = file)




file <- "Simulations/run_3_variable_server.RData"
load(file)
### analysis of the results ###
library(tidyverse)


# aaa = sims_table |> group_by(beta, gamma, N, p_0I, q_I) |> 
#   summarise(n_reps = n())
# 
# par(mfrow = c(4, 4))
# for(i in 1:nrow(aaa)) {
#   
#   s <- aaa[i, ]
#   
#   my_scenario = tot_res |> filter(beta == s$beta, gamma == s$gamma, N == s$N, p_0I == s$p_0I, q_I == s$q_I, reps == 1, configuration == "bT")
#   plot(my_scenario$y_m[[1]], main = paste("beta", s$beta, "gamma", round(s$gamma, 2), "qI", s$q_I, "p0I", s$p_0I, "N", s$N))
#   
# }
# par(mfrow = c(1, 1))

edited <- tot_res |> mutate(
  max_cusum = map_dbl(cusum, max),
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
  filter(q_I == 0.1, p_0I == 0.01, N == 1e6) |>
  group_by(configuration) |>
  summarise(tresh = quantile(max_cusum, probs = .99)) |> deframe()

save(thresholds, file = "Simulations/tresholds.RData")


# ~~~~~~~~~~~~~~~~~~~~~~~ #
#      EXPLORATION        #
# ~~~~~~~~~~~~~~~~~~~~~~~ #

edited |>
  group_by(beta, gamma, q_vec, p_0vec, N, configuration) |>
  summarise(
    beta_mean_error = mean(epsilon_beta, na.rm = T),
    gamma_mean_error = mean(epsilon_gamma, na.rm = T),
    q_I_mean_error = mean(epsilon_qI, na.rm = T),
    p0_I_mean_error = mean(epsilon_p_0I, na.rm = T),
    gamma_mean = mean(gamma_est, na.rm = T),
    gamma_sd = sd(gamma_est, na.rm = T),
    cs = mean(max_cusum),
    n = n()
  ) |> View()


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
  scale_y_log10()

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

## looking into individual cases ##

zoom <- edited |> filter(
  max_cusum > 10) |>
  arrange(max_cusum)

l = 1
u <- nrow(zoom)

for (i in l:u) {
  par(mfrow=c(2, 1))
  zoom[i, ]$cusum[[1]] |> plot(main = i)
  zoom[i, ]$y_m[[1]] |> plot(main = zoom[i, ]$configuration)
}


# save the zoomed cases to a separate r file
to_save <- zoom[c(45, 39, 38, 31, 26, 12, 10), ]

for (i in 1:nrow(to_save)) {
  # save the zoomed cases to a csv file
  z <- to_save[i, ]
  write.csv(z$y_m[[1]], file = paste("Workbench/broken_cases/adam0.05_0.9/", z$reps, "beta", z$beta, "gamma", z$gamma, "qI", z$q_I, "p0I", z$p_0I, "N", z$N, "conf", z$configuration,".csv", sep = "_"))
}


library(plotly)

i <- 1


p1 <- with(to_save[i, ], {
  ggplot(data.frame(x = seq_along(y_m[[1]]), y = y_m[[1]])) +
    geom_point(aes(x = x, y = y)) +
    ggtitle("Plot 1: y_m")
}) |> ggplotly()

p2 <- with(to_save[i, ], {
  ggplot(data.frame(x = seq_along(cusum[[1]]), y = cusum[[1]])) +
    geom_point(aes(x = x, y = y)) +
    ggtitle("Plot 2: cusum")
}) |> ggplotly()

p3 <- with(to_save[i, ], {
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


zoom <- edited |> filter(
  configuration == "bT")

zoom <- zoom |> mutate(diffCusum = map(cusum, diff))
zoom <- zoom |> mutate(maxDiffCusum = map_dbl(diffCusum, max))

zoom <- zoom |> arrange(maxDiffCusum)
par(mfrow = c(1, 1))
plot(zoom$cusum[[440]])

zoom <- zoom |> mutate(cp = map_dbl(cusum, which.max))
hist(zoom$cp, breaks = 40)
plot(zoom$cp, zoom$max_cusum)
plot(ecdf(zoom$max_cusum))
quantile(zoom$max_cusum, 0.99)

max(abs(zoom$beta_est - zoom$beta))
## all good, threshold around 10


zoom <- edited |> filter(
  configuration == "bT_gF")

zoom <- zoom |> mutate(diffCusum = map(cusum, diff))
zoom <- zoom |> mutate(maxDiffCusum = map_dbl(diffCusum, max))

zoom <- zoom |> arrange(maxDiffCusum)
par(mfrow = c(1, 1))
plot(zoom$cusum[[445]])

zoom <- zoom |> mutate(cp = map_dbl(cusum, which.max))
hist(zoom$cp, breaks = 40)
plot(zoom$cp, zoom$max_cusum)
plot(ecdf(zoom$max_cusum))
quantile(zoom$max_cusum, 0.99)

max(abs(zoom$beta_est - zoom$beta))
max(abs(zoom$gamma_est - zoom$gamma))

zoom <- zoom |> arrange(abs(beta_est - beta))
i <- 447
plot(zoom$cusum[[i]])
zoom$beta_est[i]
zoom$gamma_est[i]
# some missestimates, but mostly beta / gamma well estimated, i.e. non-identifiability issues

## all in all, all good, threshold around 10



zoom <- edited |> filter(
  configuration == "bT_gF_qIF")

zoom <- zoom |> mutate(diffCusum = map(cusum, diff))
zoom <- zoom |> mutate(maxDiffCusum = map_dbl(diffCusum, max))

zoom <- zoom |> arrange(maxDiffCusum)
par(mfrow = c(1, 1))
plot(zoom$cusum[[447]])

zoom <- zoom |> mutate(cp = map_dbl(cusum, which.max))
hist(zoom$cp, breaks = 40)
plot(zoom$cp, zoom$max_cusum)
plot(ecdf(zoom$max_cusum))
quantile(zoom$max_cusum, 0.99)

max(abs(zoom$beta_est - zoom$beta))
max(abs(zoom$gamma_est - zoom$gamma))
max(abs(zoom$qI_est - zoom$q_I))

zoom <- zoom |> arrange(abs(qI_est - q_I))
i <- 447
plot(zoom$cusum[[i]])
zoom$beta_est[i]
zoom$gamma_est[i]
zoom$qI_est[i]
# some missestimates, but mostly beta / gamma well estimated, i.e. non-identifiability issues

zoom <- zoom |> arrange(max_cusum)
i <- 445
plot(zoom$cusum[[i]])

## all in all, all good, threshold around 10



zoom <- edited |> filter(
  configuration == "bT_gF_pIF_qIF")

zoom <- zoom |> mutate(diffCusum = map(cusum, diff))
zoom <- zoom |> mutate(maxDiffCusum = map_dbl(diffCusum, max))

zoom <- zoom |> arrange(maxDiffCusum)
par(mfrow = c(1, 1))
plot(zoom$cusum[[450]])

zoom <- zoom |> mutate(cp = map_dbl(cusum, which.max))
hist(zoom$cp, breaks = 40)
plot(zoom$cp, zoom$max_cusum)
plot(ecdf(zoom$max_cusum))
quantile(zoom$max_cusum, 0.99)
sum(zoom$max_cusum > 20)

max(abs(zoom$beta_est - zoom$beta))
max(abs(zoom$gamma_est - zoom$gamma))
max(abs(zoom$qI_est - zoom$q_I))
max(abs(zoom$pI_est - zoom$p_0I))
sum(abs(zoom$qI_est - zoom$q_I) > 0.1) # 53

zoom <- zoom |> arrange(abs(qI_est - q_I))
i <- 450
plot(zoom$cusum[[i]])
zoom$beta_est[i]
zoom$gamma_est[i]
zoom$qI_est[i]
# some missestimates, but mostly beta / gamma well estimated, i.e. non-identifiability issues

zoom <- zoom |> arrange(max_cusum)
i <- 450
plot(zoom$cusum[[i]])

## convergence to the wrong local minimum issues, threshold would be 65 because of it, at least 53 / 450 cases

