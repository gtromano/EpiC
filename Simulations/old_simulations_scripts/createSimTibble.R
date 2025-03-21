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




