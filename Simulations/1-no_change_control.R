## future settings ##
library(future)
# CORES <- 8
# plan(multicore, workers = CORES) # multicore on local machine
# #plan(cluster, workers = rep("REMOTE@REMOTE", CORES)) # multicore on remote machine
# options(future.globals.maxSize = 8000 * 1024^2)

source("Simulations/0-imports_and_tools.R") # you can set your pyhon enviroment here


REPS = 2
source("Simulations/createSimTibble.R")


# Function to generate SIR data
generate_SIR_data <- function(beta, gamma,
                              p_0 = c(0.99, 0.01, 0.0), q = c(0.0, 0.1, 0.0), 
                              N = 100000, T = 200, cpts = T) {
  
  # Combine fixed and changing parameters
  parameters_sim <- list(p_0 = p_0, q = q, gamma = TRUE, beta = TRUE)
  
  # Call the simulate function with the combined parameters
  data <- simulate(Model = SIR, parameters_guidance = parameters_sim, 
                   change_param_values = list(gamma = gamma, beta = beta), 
                   cpts = np_array(as.vector(cpts)), T = as.integer(T), N = N)
  
  # Return the simulated data
  return(data)
}



run_one_scenario <- function(reps, beta, gamma, p_0, q, N) {
  
  my_data <- generate_SIR_data(gamma = c(gamma, gamma), beta =  c(beta, beta), p_0 = p_0, q = q, N = N, T = 300)
  
  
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
  
  run_single_change <- safely(run_single_change)

    pF_qF_gT_bT = run_single_change(list(p_0 = FALSE, q = FALSE, gamma = TRUE, beta = TRUE)) |> list()
    pK_qK_gT_bT = run_single_change(list(p_0 = p_0, q = q, gamma = TRUE, beta = TRUE)) |> list()
    pF_qF_gF_bT = run_single_change(list(p_0 = FALSE, q = FALSE, gamma = FALSE, beta = TRUE)) |> list()
    pK_qK_gF_bT = run_single_change(list(p_0 = p_0, q = q, gamma = FALSE, beta = TRUE)) |> list()
    pK_qK_gK_bT = run_single_change(list(p_0 = p_0, q = q, gamma = gamma, beta = TRUE)) |> list()

  tibble(
    reps = reps,
    beta = beta,
    gamma = gamma,
    p_0 = p_0 |> list(),
    q = q |> list(),
    N = N,
    y = list(my_data),
    pF_qF_gT_bT, pK_qK_gT_bT, pF_qF_gF_bT, pK_qK_gF_bT, pK_qK_gK_bT
  )
}


tot_res <- future_pmap(simTable[26:28, ], run_one_scenario, .progress = TRUE)

tot_res_long <- tot_res |> 
  reduce(rbind) |>
  pivot_longer(names_to = "configuration", values_to = "output", -c(reps, beta, gamma, p_0, q, N, y))


tot_res_formatted <- tot_res_long %>% mutate(
  y_m = map(y, \(.x) convert_data_to_R(.x)),
  cusum = output |> map(\(o) o[[1]][[3]]$numpy()),
  est_model_p = output |> map(\(o) o[[1]][[2]]$export_final_parameters())
)
tot_res_formatted <- tot_res_formatted |> select(-y, -output)

# TODO: fix the bloody order of est_model_p TO BE DONE IN PYTHON AAAAAAAAA
# TODO: estimation of the p_0 parameters is unconstrained and POOR

save(tot_res_formatted, file = "Simulations/run1.RData")
load("Simulations/run1.RData")

tot_res_formatted |> select(cusum, configuration) |>
  pmap(\(cusum, configuration) plot(cusum, main = as.character(configuration), ylim = c(0, max(cusum))))
