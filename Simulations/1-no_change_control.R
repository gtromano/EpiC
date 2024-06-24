## future settings ##
library(future)
# CORES <- 30
# plan(multicore, workers = CORES) # multicore on local machine
# plan(cluster, workers = rep("REMOTE@REMOTE", CORES)) # multicore on remote machine
# options(future.globals.maxSize = 8000 * 1024^2)

source("Simulations/0-imports_and_tools.R") # you can set your pyhon enviroment here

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


run_single_change <- function(parameter_guidance)
  epic_single_change(
    y = data[[2]],
    N = N,
    Model = SIR,
    parameter_guidance = parameter_guidance,
    thres = Inf,
    likelihood = PAL
  )

run_single_change <- safely(run_single_change)

run_one_scenario <- function(reps, beta, gamma, p_0, q, N) {
  data <- generate_SIR_data(gamma = c(gamma, gamma), beta =  c(beta, beta), p_0 = p_0, q = q, N = N)
  est_all <-        run_single_change(list(p_0 = FALSE, q = FALSE, gamma = TRUE, beta = TRUE)) |> list()
  est_beta <-       run_single_change(list(p_0 = p_0, q = q, gamma = gamma, beta = TRUE)) |> list()
  est_gamma <-      run_single_change(list(p_0 = p_0, q = q, gamma = TRUE, beta = beta)) |> list()
  est_beta_gamma <- run_single_change(list(p_0 = p_0, q = q, gamma = TRUE, beta = TRUE)) |> list()
  
  tibble(reps = reps, p_0 = p_0, q = q, N = N, data = list(data), est_all, est_beta, est_gamma, est_beta_gamma)
}

tot_res <- future_pmap(simTable[1:3, ], run_one_scenario, .progress = TRUE)

save(tot_res, file = "Simulations/run0.RData")
