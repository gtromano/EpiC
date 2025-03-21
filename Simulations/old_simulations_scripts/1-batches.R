## future settings ##
library(future)
CORES <- 25

plan(multicore, workers = CORES) # multicore on local machine
options(future.globals.maxSize = 12000 * 1024^2)

## r libraries ##
library(purrr)
library(furrr)
library(dplyr)
library(tidyr)

### modified to accept lower and upper bounds for the subset ###
args <- commandArgs(trailingOnly = TRUE)
lower <- as.integer(args[1])
upper <- as.integer(args[2])


# Adjust REPS if necessary
REPS <- 10

# load the simulation table
source("Simulations/createSimTibble.R")

# Subset sims_table for the given range
sims_subset <- sims_table[lower:upper, ]


run_one_scenario <- function(reps, beta, gamma, p_0I, p_0R, q_S, q_I, q_R, N) {
  
  
  # importing the python modules and helper functions
  source("Simulations/0-pyimports_and_tools.R")
  
  # generate data
  my_data <- generate_SIR_data(gamma = c(gamma, gamma), beta =  c(beta, beta),
                               p_0I = p_0I, p_0R = p_0R,
                               q_S = q_S, q_I = q_I, q_R = q_R,
                               N = N, T = 200)
  
  # just a lambda running a single change scenario
  run_single_change <- function(parameter_guidance) {
    epic_single_change(
      y = my_data[[2]],
      N = N,
      Model = SIR,
      parameter_guidance = parameter_guidance,
      thres = Inf,
      likelihood = PAL
    )
  }
  # safely to prevent bugs
  run_single_change <- safely(run_single_change)
  
  # here we run the lambda function over a variety of model configurations
  
  bT <- run_single_change(
    list(p_0I = p_0I, p_0R = p_0R,
         q_S = q_S, q_I = q_I, q_R = q_R,
         gamma = gamma, beta = TRUE)
  ) |> list()
  
  bT_gF <- run_single_change(
    list(p_0I = p_0I, p_0R = p_0R,
         q_S = q_S, q_I = q_I, q_R = q_R,
         gamma = FALSE, beta = TRUE)
  ) |> list()
  
  # bT_gT <- run_single_change(
  # list(p_0I = p_0I, p_0R = p_0R,
  #       q_S = q_S, q_I = q_I, q_R = q_R,
  #       gamma = TRUE, beta = TRUE)
  #       ) |> list()
  
  bT_gF_qIF <- run_single_change(
    list(p_0I = p_0I, p_0R = p_0R,
         q_S = q_S, q_I = FALSE, q_R = q_R,
         gamma = FALSE, beta = TRUE)
  ) |> list()
  
  # bT_gF_pIF <- run_single_change(
  # list(p_0I = FALSE, p_0R = p_0R,
  #       q_S = q_S, q_I = q_I, q_R = q_R,
  #       gamma = FALSE, beta = TRUE)
  #       ) |> list()
  
  bT_gF_pIF_qIF <- run_single_change(
    list(p_0I = FALSE, p_0R = p_0R,
         q_S = q_S, q_I = FALSE, q_R = q_R,
         gamma = FALSE, beta = TRUE)
  ) |> list()
  
  # bT_allF <- run_single_change(
  # list(p_0I = FALSE, p_0R = FALSE,
  #       q_S = FALSE, q_I = FALSE, q_R = FALSE,
  #       gamma = FALSE, beta = TRUE)
  #       ) |> list()
  
  
  # we store the first outputs in a tibble, in preparation for conversion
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
    #bT_gT = bT_gT,
    bT_gF_qIF = bT_gF_qIF,
    #bT_gF_pIF = bT_gF_pIF,
    bT_gF_pIF_qIF = bT_gF_pIF_qIF
    #bT_allF = bT_allF
  ) |> 
    pivot_longer(names_to = "configuration", values_to = "output", -c(reps, beta, gamma, p_0I, p_0R, q_S, q_I, q_R, N, y))
  
  # summarising and converting data to r before exporting
  out_formatted <- out %>% mutate(
    y_m = map(y, \(.x) convert_data_to_R(.x)),
    cusum = output |> map_if(\(o) is.null(o$error), \(o) o[[1]][[3]]$numpy()),
    est_model_p = output |> map_if(\(o) is.null(o$error), \(o) o[[1]][[2]]$export_final_parameters())
  ) |> select(-y, -output)
  
  out_formatted
}


# Run the simulation on the subset of sims_table
tot_res <- future_pmap(sims_subset, run_one_scenario, .progress = TRUE)

# Combine results and save to a unique file
#tot_res <- tot_res |> list_rbind()
file <- paste0("Simulations/run_subset_", lower, "_", upper, ".RData")
save(tot_res, file = file)

# Optional: you can load and check the file later
# load(file)
