library(reticulate)
library(dplyr)
library(tidyr)
library(ggplot2)
library(plotly)

use_python(".venv/bin/python")
pd <- import("pandas")
pickle_data <- pd$read_pickle("Simulations/outputs/2_single_outputs.pkl")
# cp_est holds numpy arrays, which reticulate turns into 1-d R arrays; dplyr's if_else rejects those
tot_res <- tibble(pickle_data) %>% mutate(cp_est = lapply(cp_est, as.vector))

# Unnest cp_est column and create a detected flag
tot_res_long <- tot_res %>%
  unnest(cp_est) %>%
  mutate(detected = if_else(cp_est > 0, "true", "false"),
         configuration = factor(configuration, levels = c("bT", "bT_gF", "bT_gF_qIF", "bT_gF_pIF_qIF")),
         cpts = unlist(cpts)
  )
configs <- levels(tot_res_long$configuration) %||% unique(tot_res_long$configuration)

make_fig <- function(cfg) {
  df <- tot_res_long %>% filter(configuration == cfg)
  g <- ggplot(df, aes(x = cp_est, fill = detected)) +
    geom_histogram(binwidth = 1) +
    labs(x = "Estimated Changepoints", y = "Count") +
    ggtitle(paste("Single change. Configuration:", cfg)) +
    facet_grid(cpts + N ~ delta_b1) +
    theme_minimal()
  ggplotly(g, dynamicTicks = TRUE)
}

# one ggplotly per configuration
figs <- lapply(configs, make_fig)
n_traces <- sapply(figs, function(f) length(f$x$data))

# start with the first configuration
p <- figs[[1]]

# append the other configurations' traces, set them invisible
if (length(figs) > 1) {
  for (i in 2:length(figs)) {
    for (tr in figs[[i]]$x$data) {
      tr$visible <- FALSE        # hide initially
      p$x$data <- c(p$x$data, list(tr))
    }
  }
}

# build dropdown that toggles entire trace blocks per configuration
offsets <- c(0, cumsum(n_traces))  # where each config's traces start/end
buttons <- lapply(seq_along(configs), function(i) {
  vis <- rep(FALSE, sum(n_traces))
  vis[(offsets[i] + 1):offsets[i + 1]] <- TRUE
  list(
    method = "update",
    args = list(
      list(visible = vis),
      list(title = paste("Single change. Configuration:", configs[i]))
    ),
    label = as.character(configs[i])
  )
})

p <- p %>%
  layout(
    updatemenus = list(
      list(buttons = buttons, direction = "down", x = 1.05, y = 1)
    ),
    title = paste("Single change. Configuration:", configs[1])
  )

p
html_file <- file.path(getwd(), "Simulations/interactives/one_change.html")
htmlwidgets::saveWidget(p, file = html_file, selfcontained = TRUE, title = "Single change")
unlink(sub("\\.html$", "_files", html_file), recursive = TRUE)  # the page is self-contained


### ~~~~~~~~~~~~~~~~ ###
### multiple changes ###
### ~~~~~~~~~~~~~~~~ ###

pickle_data <- pd$read_pickle("Simulations/outputs/3_multiple_outputs.pkl")
tot_res <- tibble(pickle_data)

# Unnest cp_est column and create a detected flag. cp_est is -1 when nothing is detected, so each
# replicate gets one entry at -1 per missed change (2 minus the number detected, at least 0):
# the red bar counts missed changes, as in Fig. 6 of the paper (plotting_for_paper.R)
tot_res_long <- tot_res %>%
  mutate(cp_est = lapply(cp_est, \(cp) {
    found <- cp[cp > 0]
    c(found, rep(-1, max(0, 2 - length(found))))
  })) %>%
  unnest(cp_est) %>%
  mutate(detected = if_else(cp_est > 0, "true", "false"),
         configuration = factor(configuration, levels = c("bT", "bT_gF", "bT_gF_qIF", "bT_gF_pIF_qIF")),
  )

configs <- levels(tot_res_long$configuration) %||% unique(tot_res_long$configuration)

make_fig <- function(cfg) {
  df <- tot_res_long %>% filter(configuration == cfg)
  g <- ggplot(df, aes(x = cp_est, fill = detected)) +
    geom_histogram(binwidth = 1) +
    labs(x = "Estimated Changepoints", y = "Count") +
    ggtitle(paste("Multiple Changes. Configuration:", cfg)) +
    facet_grid(N ~ delta_b1 + delta_b2) +
    theme_minimal()
  ggplotly(g, dynamicTicks = TRUE)
}

# one ggplotly per configuration
figs <- lapply(configs, make_fig)
n_traces <- sapply(figs, function(f) length(f$x$data))

# start with the first configuration
p <- figs[[1]]

# append the other configurations' traces, set them invisible
if (length(figs) > 1) {
  for (i in 2:length(figs)) {
    for (tr in figs[[i]]$x$data) {
      tr$visible <- FALSE        # hide initially
      p$x$data <- c(p$x$data, list(tr))
    }
  }
}

# build dropdown that toggles entire trace blocks per configuration
offsets <- c(0, cumsum(n_traces))  # where each config's traces start/end
buttons <- lapply(seq_along(configs), function(i) {
  vis <- rep(FALSE, sum(n_traces))
  vis[(offsets[i] + 1):offsets[i + 1]] <- TRUE
  list(
    method = "update",
    args = list(
      list(visible = vis),
      list(title = paste("Multiple Changes. Configuration:", configs[i]))
    ),
    label = as.character(configs[i])
  )
})

p <- p %>%
  layout(
    updatemenus = list(
      list(buttons = buttons, direction = "down", x = 1.05, y = 1)
    ),
    title = paste("Multiple Changes. Configuration:", configs[1])
  )

p
html_file <- file.path(getwd(), "Simulations/interactives/mult_change.html")
htmlwidgets::saveWidget(p, file = html_file, selfcontained = TRUE, title = "Multiple Changes")
unlink(sub("\\.html$", "_files", html_file), recursive = TRUE)  # the page is self-contained

