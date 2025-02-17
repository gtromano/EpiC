
load("/home/pein/Desktop/EpiC/Workbench/broken_cases/broken_cases.RData")

ret <- to_save

ret$configuration

i <- 7

plot(ret$cusum[i][[1]])
plot(ret$cusum[i][[1]], xlim = c(0, 40))
# bump in the cusum from the beginning

cp <- 1
plot(ret$loss_history[[i]][, 200], pch = 16, ylim = c(1, 1.5))
points(ret$loss_history[[i]][, cp], pch = 16, col = "red")

ret$beta[i]
plot(exp(ret$param_history[[i]][, 200, 1]), ylim = c(0.299, 0.36), pch = 16)
abline(h = exp(ret$param_history[[i]][length(exp(ret$param_history[[i]][, 200, 1])), 200, 1]))
points(exp(ret$param_history[[i]][, cp, 1]), col = "red", pch = 16)
abline(h = exp(ret$param_history[[i]][length(exp(ret$param_history[[i]][, cp, 1])), cp, 1]), col = "red")
points(exp(ret$param_history[[i]][, cp, 2]), col = "blue", pch = 16)
abline(h = exp(ret$param_history[[i]][length(exp(ret$param_history[[i]][, cp, 2])), cp, 2]), col = "blue")
abline(h = ret$beta[i])

## TODO 
# check likelihood for file 7
# is true parameter and the estimated if cp = 1 better for the whole segment thanbthe estimated one or not?

#######

i <- 6

plot(ret$cusum[i][[1]])
plot(ret$cusum[i][[1]], xlim = c(50, 80))
# large cusum values, maximum at 60

cp <- 60
plot(ret$loss_history[[i]][, 200], pch = 16, ylim = c(1, 1.5))
points(ret$loss_history[[i]][, cp], pch = 16, col = "red")

ret$beta[i]
plot(exp(ret$param_history[[i]][, 200, 1]), ylim = c(0.19, 0.21), pch = 16)
abline(h = exp(ret$param_history[[i]][length(exp(ret$param_history[[i]][, 200, 1])), 200, 1]))
points(exp(ret$param_history[[i]][, cp, 1]), col = "red", pch = 16)
abline(h = exp(ret$param_history[[i]][length(exp(ret$param_history[[i]][, cp, 1])), cp, 1]), col = "red")
points(exp(ret$param_history[[i]][, cp, 2]), col = "blue", pch = 16)
abline(h = exp(ret$param_history[[i]][length(exp(ret$param_history[[i]][, cp, 2])), cp, 2]), col = "blue")
abline(h = ret$beta[i])

## TODO does not exists
points(exp(ret$param_history[[i]][, 200, 3]), col = "orange", pch = 16)
abline(h = exp(ret$param_history[[i]][length(exp(ret$param_history[[i]][, cp, 1])), cp, 1]), col = "orange")
points(exp(ret$param_history[[i]][, cp, 3]), col = "purple", pch = 16)
abline(h = exp(ret$param_history[[i]][length(exp(ret$param_history[[i]][, cp, 2])), cp, 2]), col = "purple")



#######

i <- 5

plot(ret$cusum[i][[1]])
plot(ret$cusum[i][[1]], xlim = c(50, 80))
# large jumps in cusum values

cp <- 40
plot(ret$loss_history[[i]][, 200], pch = 16, ylim = c(1.1, 1.2))
points(ret$loss_history[[i]][, cp], pch = 16, col = "red")

ret$beta[i]
plot(exp(ret$param_history[[i]][, 200, 1]), pch = 16)
# beta has not converged to the true local minimum
abline(h = exp(ret$param_history[[i]][length(exp(ret$param_history[[i]][, 200, 1])), 200, 1]))
points(exp(ret$param_history[[i]][, cp, 1]), col = "red", pch = 16)
abline(h = exp(ret$param_history[[i]][length(exp(ret$param_history[[i]][, cp, 1])), cp, 1]), col = "red")
points(exp(ret$param_history[[i]][, cp, 2]), col = "blue", pch = 16)
abline(h = exp(ret$param_history[[i]][length(exp(ret$param_history[[i]][, cp, 2])), cp, 2]), col = "blue")
abline(h = ret$beta[i])


# others look similar
i <- 1

plot(ret$cusum[i][[1]])
