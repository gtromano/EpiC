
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


generateTable <- function(reps, combinedGrid, grid, defaultValues, changeParams = NULL) {
  # Get lengths of each grid
  nCombined <- length(combinedGrid[[1]])
  nGrid <- length(grid[[1]])
  
  # Calculate total rows
  numRows <- reps * nCombined * nGrid
  
  # Initialize tibble with default columns
  ret <- tibble(reps = integer(numRows), beta = numeric(numRows), gamma = numeric(numRows), N = numeric(numRows))
  
  # Add combined grid parameters
  for (i in seq_along(combinedGrid)) {
    ret[[names(combinedGrid)[i]]] <- rep(
      unlist(combinedGrid[[i]]),
      each = nGrid,
      times = reps
    )
  }
  
  # Add grid parameters
  for (i in seq_along(grid)) {
    ret[[names(grid)[i]]] <- rep(
      unlist(grid[[i]]),
      each = 1,
      times = reps * nCombined
    )
  }
  
  # Add default values
  for (i in seq_along(defaultValues)) {
    ret[[names(defaultValues)[i]]] <- rep(
      defaultValues[[i]],
      numRows
    )
  }
  
  
  # Add repetitions
  ret$reps <- rep(1:reps, each = nCombined * nGrid)

  # Add change parameters if provided
  if (!is.null(changeParams)) {
    ret <- do.call(expand_grid, changeParams) |> pmap(\(...) cbind(ret, ...)) |> reduce(rbind)
  }
  
  ret
}




