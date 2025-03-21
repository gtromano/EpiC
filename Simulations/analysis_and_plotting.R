

##### ANALYSIS OF 3 - MULTIPLE CHANGES IN BETA ######


library(tidyverse)
library(plotly)
library(gridExtra)
library(cowplot)


library(reticulate)
use_python(".venv/bin/python")
pd <- import("pandas")
pickle_data <- pd$read_pickle("Simulations/combined_results.pkl")
tot_res <- tibble(pickle_data)


# Unnest cp_est column and create a detected flag
tot_res_long <- tot_res %>%
  unnest(cp_est) %>%
  mutate(detected = cp_est > 0)

# Create the histogram plot with facets based on configuration, N, delta_b1, and delta_b2.
hist_plot <- ggplot(tot_res_long, aes(x = cp_est, fill = detected)) +
  geom_histogram(binwidth = 1) +
  labs(x = "Estimated Changepoints",
       y = "Count") +
  facet_grid(configuration + N ~ delta_b1 + delta_b2) + 
  theme_minimal()

hist_plot |> ggplotly()

# Now prepare the data for the example time series plot.
# Assume that each row in tot_res has a list column y_m containing a numeric vector,
# and we want to plot y_m[[1]] for each observation.

# First, extract the first series from y_m
tot_res_example <- tot_res %>%
  filter(N == 1e6, configuration == "bT", reps == 1) %>%
  mutate(time = map(y_m, ~ seq_along(.x))) %>%
  # unnest both time and example_series so that we have one row per time point per observation
  unnest(c(time, y_m))

# Create the time series plot with the same facet structure.
# We use the same faceting variables. Adjust the aesthetics as needed.
ts_plot <- ggplot(tot_res_example, aes(x = time, y = y_m)) +
  geom_line() +
  labs(x = "Time", y = "y_m (example)") +
  facet_grid(. ~ delta_b1 + delta_b2) +
  theme_minimal()


# Print the combined plot
combined_plot <- plot_grid(ts_plot, hist_plot, ncol = 1, align = "v", rel_heights = c(1, 1))

# Display the combined plot
print(combined_plot)