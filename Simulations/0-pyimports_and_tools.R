library(reticulate)

## import Epic from python ##
use_python(".venv/bin/python")
source_python("package/EpiC/imports_for_r.py")


convert_data_to_R <- function(data) {
  observed <- data[[2]]$numpy()
  observed[, 1, 1:3][,2]
}

# Function to generate SIR data
generate_SIR_data <- function(beta, gamma,
                              p_0I = 0.01,
                              p_0R = 0.0,
                              q_S = 0.0,
                              q_I = 0.1,
                              q_R = 0.0,
                              N = 100000, T = 200, cpts = T) {
  
  # Combine fixed and changing parameters
  parameters_sim <- list(p_0I = p_0I, p_0R = p_0R,
                         q_S = q_S, q_I = q_I, q_R = q_R, 
                         gamma = TRUE, beta = TRUE)
  
  # Call the simulate function with the combined parameters
  data <- simulate(Model = SIR, parameters_guidance = parameters_sim, 
                  change_param_values = list(gamma = gamma, beta = beta), 
                  cpts = np_array(as.vector(cpts)), T = as.integer(T), N = N)
  
  # Return the simulated data
  return(data)
}