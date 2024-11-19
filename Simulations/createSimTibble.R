
generateTable <- function(reps, combinedGrid, grid, defaultValues) {
  ret <- tibble(reps = 0, beta = 0, gamma = 0, N = 0,
                .rows = reps * length(combinedGrid[[1]]) * length(grid[[1]]))
  
  
  ret$reps <- rep(1:reps, each = length(combinedGrid[[1]]) * length(grid[[1]]))
  
  # add combined grid to the tibble: combinedGrid gets repeated reps * length(grid[[1]]) times
  for (i in seq_along(combinedGrid)) {
    for (j in seq_along(combinedGrid[[1]])) {
      for (l in j + length(combinedGrid[[1]]) * 0:(reps * length(grid[[1]]) - 1)) {
        ret[[names(combinedGrid)[i]]][l] <- combinedGrid[[i]][[j]]
      }
    }
  }
  
  # add combined grid to the tibble: each value gets repeated length(combinedGrid[[1]]) times 
  #                                  and the resulting object gets repeated reps times
  for (i in seq_along(grid[[1]])) {
    index <- rep(0:(reps - 1) * length(combinedGrid[[1]]) * length(grid[[1]]), each = length(combinedGrid[[1]])) +
      (i - 1) * length(combinedGrid[[1]]) + 1:length(combinedGrid[[1]])
    for (l in index)
      ret[[names(grid)[[1]]]][l] <- grid[[1]][[i]]
  }
  
  for (i in seq_along(defaultValues)) {
    for (l in 1:(reps * length(combinedGrid[[1]]) * length(grid[[1]]))) {
      ret[[names(defaultValues)[[i]]]][l] <- defaultValues[[i]]
    }
  }
  
  ret
}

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
