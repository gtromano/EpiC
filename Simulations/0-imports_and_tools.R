## r libraries ##
library(purrr)
library(furrr)
library(dplyr)
library(tidyr)
library(reticulate)

## import Epic from python ##
use_python(".venv/bin/python")
source_python("ChangePoint/Scripts/imports_for_r.py")

convert_data_to_R <- function(data) {
  observed <- data[[2]]$numpy()
  observed[, 1, 1:3][,2]
}
