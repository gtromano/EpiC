## future settings ##
library(future)
CORES <- 30
plan(multisession, workers = CORES) # multicore on local machine
#plan(cluster, workers = rep("REMOTE@REMOTE", CORES)) # multicore on remote machine
options(future.globals.maxSize = 8000 * 1024^2)

## r libraries ##
library(purrr)
library(furrr)
library(dplyr)
library(tidyr)


### run one scenario ###
# run one scenario creates a self-contained python enviroment that could be run 
# in parallel using futures. 
# we can run this function using a future_map, for instance

run_one_scenario <- function(reps, beta, gamma, p_0, q, N) {


  # importing the python modules and helper functions
  source("Simulations/0-pyimports_and_tools.R")

  # generate data
  my_data <- generate_SIR_data(gamma = c(gamma, gamma), beta =  c(beta, beta), p_0 = p_0, q = q, N = N, T = 200)
  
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
  # saefly to prevent bugs
  run_single_change <- safely(run_single_change)

  # here we run the lambda over a variety of model configurations
  #pF_qF_gT_bT = run_single_change(list(p_0 = FALSE, q = FALSE, gamma = TRUE, beta = TRUE)) |> list()
  pK_qK_gT_bT = run_single_change(list(p_0 = p_0, q = q, gamma = TRUE, beta = TRUE)) |> list()
  #pF_qF_gF_bT = run_single_change(list(p_0 = FALSE, q = FALSE, gamma = FALSE, beta = TRUE)) |> list()
  pK_qK_gF_bT = run_single_change(list(p_0 = p_0, q = q, gamma = FALSE, beta = TRUE)) |> list()
  pK_qK_gK_bT = run_single_change(list(p_0 = p_0, q = q, gamma = gamma, beta = TRUE)) |> list()

  # we store the first outputs in a tibble, in preparation for conversion
  out <- tibble(
    reps = reps,
    beta = beta,
    gamma = gamma,
    p_0 = p_0 |> list(),
    q = q |> list(),
    N = N,
    y = list(my_data),
    #pF_qF_gT_bT,
    pK_qK_gT_bT,
    #pF_qF_gF_bT,
    pK_qK_gF_bT,
    pK_qK_gK_bT
  ) |> 
    pivot_longer(names_to = "configuration", values_to = "output", -c(reps, beta, gamma, p_0, q, N, y))

  # summarising and converting data to r before exporting
  out_formatted <- out %>% mutate(
    y_m = map(y, \(.x) convert_data_to_R(.x)),
    cusum = output |> map_if(\(o) is.null(o$error), \(o) o[[1]][[3]]$numpy()),
    est_model_p = output |> map_if(\(o) is.null(o$error), \(o) o[[1]][[2]]$export_final_parameters())
  ) |> select(-y, -output)

  out_formatted
}


REPS = 10
source("Simulations/createSimTibble.R")


tot_res <- future_pmap(sims_table[1:8,], run_one_scenario, .progress = TRUE)

tot_res <- reduce(tot_res, rbind)

file <- "Simulations/run2.RData"
save(tot_res, file = file)
load(file)
