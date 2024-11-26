import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

import sys
# sys.path.append('../package/EpiC/')
sys.path.append('package/EpiC/')

from model import SIR
from likelihoods import PAL
from simulate import simulate
from utils import plot_epidemic
from epic import epic, epic_single_change
from imports_for_r import convert_infected_to_matrix
from likelihood_computation import grad_optimisation, likelihood_fixed_param

parameters_sim = {
    "p_0I"  : 0.01,
    "p_0R"  : 0.0,
    "q_S"   : 0.0,
    "q_I"   : 0.1,
    "q_R"   : 0.0,
    "gamma" : 0.2, 
    "beta"  : True 
}

changing_params_sim = {
    "beta"  : [0.2, 0.2]
}

N = 1e6

X_change, Y_change = simulate(
    Model = SIR,
    parameters_guidance = parameters_sim,
    change_param_values = changing_params_sim,
    cpts=[30],
    T = 200,
    N = N)
y_matrix = Y_change

plt.figure()
plt.plot(y_matrix[:,0,1])
plt.show()

  
parameters_guidance = parameters_sim
parameters_guidance["gamma"] = False
parameters_guidance["p_0I"] = False
parameters_guidance["q_I"] = False



n_grad_steps = 25000

learning_rate = 0.1
change0p1, model0p1, cusum0p1, loss0p1, log_likelihoods0p1 = epic_single_change(y_matrix,
                                                N = N,
                                                Model = SIR, 
                                                parameter_guidance = parameters_guidance, 
                                                thres = np.Inf,
                                                likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate = learning_rate), 
                                                n_grad_steps = n_grad_steps))
loss = loss0p1
minLoss = [np.min(np.stack([loss[i][cp] for i in np.arange(24000, 25000)])) for cp in np.arange(0, 200)]
diffLoss0p1_25000 = minLoss[-1] - minLoss

minLoss = [np.min(np.stack([loss[i][cp] for i in np.arange(9000, 10000)])) for cp in np.arange(0, 200)]
diffLoss0p1_10000 = minLoss[-1] - minLoss

minLoss = [np.min(np.stack([loss[i][cp] for i in np.arange(4000, 5000)])) for cp in np.arange(0, 200)]
diffLoss0p1_5000 = minLoss[-1] - minLoss

minLoss = [np.min(np.stack([loss[i][cp] for i in np.arange(2000, 3000)])) for cp in np.arange(0, 200)]
diffLoss0p1_3000 = minLoss[-1] - minLoss

minLoss = [np.min(np.stack([loss[i][cp] for i in np.arange(1000, 2000)])) for cp in np.arange(0, 200)]
diffLoss0p1_2000 = minLoss[-1] - minLoss

learning_rate = 0.05
change0p05, model0p05, cusum0p05, loss0p05, log_likelihoods0p05 = epic_single_change(y_matrix,
                                                N = N,
                                                Model = SIR, 
                                                parameter_guidance = parameters_guidance, 
                                                thres = np.Inf,
                                                likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate = learning_rate), 
                                                n_grad_steps = n_grad_steps))
loss = loss0p05
minLoss = [np.min(np.stack([loss[i][cp] for i in np.arange(24000, 25000)])) for cp in np.arange(0, 200)]
diffLoss0p05_25000 = minLoss[-1] - minLoss

minLoss = [np.min(np.stack([loss[i][cp] for i in np.arange(9000, 10000)])) for cp in np.arange(0, 200)]
diffLoss0p05_10000 = minLoss[-1] - minLoss

minLoss = [np.min(np.stack([loss[i][cp] for i in np.arange(4000, 5000)])) for cp in np.arange(0, 200)]
diffLoss0p05_5000 = minLoss[-1] - minLoss

minLoss = [np.min(np.stack([loss[i][cp] for i in np.arange(2000, 3000)])) for cp in np.arange(0, 200)]
diffLoss0p05_3000 = minLoss[-1] - minLoss

minLoss = [np.min(np.stack([loss[i][cp] for i in np.arange(1000, 2000)])) for cp in np.arange(0, 200)]
diffLoss0p05_2000 = minLoss[-1] - minLoss

learning_rate = 0.01
change0p01, model0p01, cusum0p01, loss0p01, log_likelihoods0p01 = epic_single_change(y_matrix,
                                                N = N,
                                                Model = SIR, 
                                                parameter_guidance = parameters_guidance, 
                                                thres = np.Inf,
                                                likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate = learning_rate), 
                                                n_grad_steps = n_grad_steps))
loss = loss0p01
minLoss = [np.min(np.stack([loss[i][cp] for i in np.arange(24000, 25000)])) for cp in np.arange(0, 200)]
diffLoss0p01_25000 = minLoss[-1] - minLoss

minLoss = [np.min(np.stack([loss[i][cp] for i in np.arange(9000, 10000)])) for cp in np.arange(0, 200)]
diffLoss0p01_10000 = minLoss[-1] - minLoss

minLoss = [np.min(np.stack([loss[i][cp] for i in np.arange(4000, 5000)])) for cp in np.arange(0, 200)]
diffLoss0p01_5000 = minLoss[-1] - minLoss

minLoss = [np.min(np.stack([loss[i][cp] for i in np.arange(2000, 3000)])) for cp in np.arange(0, 200)]
diffLoss0p01_3000 = minLoss[-1] - minLoss

minLoss = [np.min(np.stack([loss[i][cp] for i in np.arange(1000, 2000)])) for cp in np.arange(0, 200)]
diffLoss0p01_2000 = minLoss[-1] - minLoss


learning_rate = 0.03
change0p03, model0p03, cusum0p03, loss0p03, log_likelihoods0p03 = epic_single_change(y_matrix,
                                                N = N,
                                                Model = SIR, 
                                                parameter_guidance = parameters_guidance, 
                                                thres = np.Inf,
                                                likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate = learning_rate), 
                                                n_grad_steps = n_grad_steps))
loss = loss0p01
minLoss = [np.min(np.stack([loss[i][cp] for i in np.arange(24000, 25000)])) for cp in np.arange(0, 200)]
diffLoss0p03_25000 = minLoss[-1] - minLoss

minLoss = [np.min(np.stack([loss[i][cp] for i in np.arange(9000, 10000)])) for cp in np.arange(0, 200)]
diffLoss0p03_10000 = minLoss[-1] - minLoss

minLoss = [np.min(np.stack([loss[i][cp] for i in np.arange(4000, 5000)])) for cp in np.arange(0, 200)]
diffLoss0p03_5000 = minLoss[-1] - minLoss

minLoss = [np.min(np.stack([loss[i][cp] for i in np.arange(2000, 3000)])) for cp in np.arange(0, 200)]
diffLoss0p03_3000 = minLoss[-1] - minLoss

minLoss = [np.min(np.stack([loss[i][cp] for i in np.arange(1000, 2000)])) for cp in np.arange(0, 200)]
diffLoss0p03_2000 = minLoss[-1] - minLoss


learning_rate = 0.02
change0p02, model0p02, cusum0p02, loss0p02, log_likelihoods0p02 = epic_single_change(y_matrix,
                                                N = N,
                                                Model = SIR, 
                                                parameter_guidance = parameters_guidance, 
                                                thres = np.Inf,
                                                likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate = learning_rate), 
                                                n_grad_steps = n_grad_steps))
loss = loss0p02
minLoss = [np.min(np.stack([loss[i][cp] for i in np.arange(24000, 25000)])) for cp in np.arange(0, 200)]
diffLoss0p02_25000 = minLoss[-1] - minLoss

minLoss = [np.min(np.stack([loss[i][cp] for i in np.arange(9000, 10000)])) for cp in np.arange(0, 200)]
diffLoss0p02_10000 = minLoss[-1] - minLoss

minLoss = [np.min(np.stack([loss[i][cp] for i in np.arange(4000, 5000)])) for cp in np.arange(0, 200)]
diffLoss0p02_5000 = minLoss[-1] - minLoss

minLoss = [np.min(np.stack([loss[i][cp] for i in np.arange(2000, 3000)])) for cp in np.arange(0, 200)]
diffLoss0p02_3000 = minLoss[-1] - minLoss

minLoss = [np.min(np.stack([loss[i][cp] for i in np.arange(1000, 2000)])) for cp in np.arange(0, 200)]
diffLoss0p02_2000 = minLoss[-1] - minLoss


minLoss = np.zeros((5, 200))
minLoss[0, :] = np.min(np.stack(loss0p1, axis = -1)[:, 24000:25000], axis = -1)
minLoss[1, :] = np.min(np.stack(loss0p05, axis = -1)[:, 24000:25000], axis = -1)
minLoss[2, :] = np.min(np.stack(loss0p03, axis = -1)[:, 24000:25000], axis = -1)
minLoss[3, :] = np.min(np.stack(loss0p02, axis = -1)[:, 24000:25000], axis = -1)
minLoss[4, :] = np.min(np.stack(loss0p01, axis = -1)[:, 24000:25000], axis = -1)

minAllLoss = np.min(minLoss, axis = 0)


plt.figure()
plt.plot(minAllLoss, color = "red")
plt.plot(minLoss[0, :], color = "black")
plt.plot(minLoss[1, :], color = "brown")
plt.plot(minLoss[2, :], color = "darkgreen")
plt.plot(minLoss[3, :], color = "orange")
plt.plot(minLoss[4, :], color = "purple")
plt.show()


plt.figure()
plt.plot(minAllLoss[-1] - minAllLoss, color = "red")
plt.plot(minLoss[0, :][-1] - minLoss[0, :], color = "black")
plt.plot(minLoss[1, :][-1] - minLoss[1, :], color = "brown")
plt.plot(minLoss[2, :][-1] - minLoss[2, :], color = "darkgreen")
plt.plot(minLoss[3, :][-1] - minLoss[3, :], color = "orange")
plt.plot(minLoss[4, :][-1] - minLoss[4, :], color = "purple")
plt.show()


W = 500

windowedMinLoss = np.zeros((5, 200, int(n_grad_steps / W)))

for i in range(int(n_grad_steps / W)):
  print(i)
  windowedMinLoss[0, :, i] = np.min(np.stack(loss0p1, axis = -1)[:, np.linspace(i * W, (i + 1) * W - 1, W).astype(int)], axis = -1)
  windowedMinLoss[1, :, i] = np.min(np.stack(loss0p05, axis = -1)[:, np.linspace(i * W, (i + 1) * W - 1, W).astype(int)], axis = -1)  
  windowedMinLoss[2, :, i] = np.min(np.stack(loss0p03, axis = -1)[:, np.linspace(i * W, (i + 1) * W - 1, W).astype(int)], axis = -1)
  windowedMinLoss[3, :, i] = np.min(np.stack(loss0p02, axis = -1)[:, np.linspace(i * W, (i + 1) * W - 1, W).astype(int)], axis = -1)
  windowedMinLoss[4, :, i] = np.min(np.stack(loss0p01, axis = -1)[:, np.linspace(i * W, (i + 1) * W - 1, W).astype(int)], axis = -1)

cp = 81
plt.figure()
plt.plot(np.linspace(1, int(n_grad_steps / W), int(n_grad_steps / W)) * W, windowedMinLoss[0, cp, :], color = "black")
plt.plot(np.linspace(1, int(n_grad_steps / W), int(n_grad_steps / W)) * W, windowedMinLoss[1, cp, :], color = "brown")
plt.plot(np.linspace(1, int(n_grad_steps / W), int(n_grad_steps / W)) * W, windowedMinLoss[2, cp, :], color = "darkgreen")
plt.plot(np.linspace(1, int(n_grad_steps / W), int(n_grad_steps / W)) * W, windowedMinLoss[3, cp, :], color = "orange")
plt.plot(np.linspace(1, int(n_grad_steps / W), int(n_grad_steps / W)) * W, windowedMinLoss[4, cp, :], color = "purple")
plt.show()


lr = 4
plt.figure()
plt.plot(np.linspace(1, int(n_grad_steps / W), int(n_grad_steps / W)) * W, windowedMinLoss[lr, 199, :], color = "black")
plt.plot(np.linspace(1, int(n_grad_steps / W), int(n_grad_steps / W)) * W, windowedMinLoss[lr, 100, :], color = "brown")
plt.plot(np.linspace(1, int(n_grad_steps / W), int(n_grad_steps / W)) * W, windowedMinLoss[lr, 80, :], color = "darkgreen")
plt.plot(np.linspace(1, int(n_grad_steps / W), int(n_grad_steps / W)) * W, windowedMinLoss[lr, 160, :], color = "orange")
plt.plot(np.linspace(1, int(n_grad_steps / W), int(n_grad_steps / W)) * W, windowedMinLoss[lr, 50, :], color = "purple")
lr = 0
plt.plot(np.linspace(1, int(n_grad_steps / W), int(n_grad_steps / W)) * W, windowedMinLoss[lr, 199, :], color = "black")
plt.plot(np.linspace(1, int(n_grad_steps / W), int(n_grad_steps / W)) * W, windowedMinLoss[lr, 100, :], color = "brown")
plt.plot(np.linspace(1, int(n_grad_steps / W), int(n_grad_steps / W)) * W, windowedMinLoss[lr, 80, :], color = "darkgreen")
plt.plot(np.linspace(1, int(n_grad_steps / W), int(n_grad_steps / W)) * W, windowedMinLoss[lr, 160, :], color = "orange")
plt.plot(np.linspace(1, int(n_grad_steps / W), int(n_grad_steps / W)) * W, windowedMinLoss[lr, 50, :], color = "purple")
plt.show()



model0p01.export_final_parameters()
model0p1.export_final_parameters()


plt.figure()
plt.plot(np.stack(loss0p1, axis = -1)[199, :])
plt.show()


plt.figure()
plt.plot(diffLoss0p1_25000, color = "black")
plt.plot(diffLoss0p05_25000, color = "brown")
plt.plot(diffLoss0p03_25000, color = "darkgreen")
plt.plot(diffLoss0p02_25000, color = "orange")
plt.plot(diffLoss0p01_25000, color = "purple")
plt.show()

plt.figure()
plt.plot(diffLoss0p01_25000, color = "red")
plt.plot(diffLoss0p01_2000, color = "black")
plt.plot(diffLoss0p01_3000, color = "brown")
plt.plot(diffLoss0p01_5000, color = "darkgreen")
plt.plot(diffLoss0p01_10000, color = "orange")
plt.plot(diffLoss0p01_25000, color = "purple")
plt.show()


plt.figure()
plt.plot(diffLoss0p01_25000, color = "red")
plt.plot(diffLoss0p02_2000, color = "black")
plt.plot(diffLoss0p02_3000, color = "brown")
plt.plot(diffLoss0p02_5000, color = "darkgreen")
plt.plot(diffLoss0p02_10000, color = "orange")
plt.plot(diffLoss0p02_25000, color = "purple")
plt.show()


plt.figure()
plt.plot(diffLoss0p01_25000, color = "red")
plt.plot(diffLoss0p03_2000, color = "black")
plt.plot(diffLoss0p03_3000, color = "brown")
plt.plot(diffLoss0p03_5000, color = "darkgreen")
plt.plot(diffLoss0p03_10000, color = "orange")
plt.plot(diffLoss0p03_25000, color = "purple")
plt.show()


plt.figure()
plt.plot(diffLoss0p01_25000, color = "red")
plt.plot(diffLoss0p05_2000, color = "black")
plt.plot(diffLoss0p05_3000, color = "brown")
plt.plot(diffLoss0p05_5000, color = "darkgreen")
plt.plot(diffLoss0p05_10000, color = "orange")
plt.plot(diffLoss0p05_25000, color = "purple")
plt.show()


plt.figure()
plt.plot(diffLoss0p01_25000, color = "red")
plt.plot(diffLoss0p1_2000, color = "black")
plt.plot(diffLoss0p1_3000, color = "brown")
plt.plot(diffLoss0p1_5000, color = "darkgreen")
plt.plot(diffLoss0p1_10000, color = "orange")
plt.plot(diffLoss0p1_25000, color = "purple")
plt.show()


plt.figure()
plt.plot(diffLoss0p01_25000, color = "red")
plt.plot(cusum0p1, color = "black")
plt.plot(cusum0p05, color = "brown")
plt.plot(cusum0p03, color = "darkgreen")
plt.plot(cusum0p02, color = "orange")
plt.plot(cusum0p01, color = "purple")
plt.show()













# file = open('loss', 'wb')

# pickle.dump(loss0p1, file)
# pickle.dump(loss0p05, file)
# pickle.dump(loss0p03, file)
# pickle.dump(loss0p02, file)
# pickle.dump(loss0p01, file)

# # close the file
# file.close()


# file = open('y', 'wb')
# pickle.dump(Y_change, file)
# file.close()


plt.figure()
plt.plot(cusum)
plt.show()

plt.figure()
plt.plot(np.stack([loss[i][124] for i in np.arange(0, 12000)]))
plt.show()





minLoss = [np.min(np.stack([loss[i][cp] for i in np.arange(3000, 4000)])) for cp in np.arange(0, 200)]
diffLoss = minLoss[-1] - minLoss




cp = 25
np.min(np.stack([loss[i][cp] for i in np.arange(3000, 4000)]))
np.min(np.stack([loss[i][cp] for i in np.arange(5000, 6000)]))
np.min(np.stack([loss[i][cp] for i in np.arange(8000, 9000)]))
np.min(np.stack([loss[i][cp] for i in np.arange(11000, 12000)]))


plt.close()





starting_values = { 
	"beta"  : [1/np.e, 1/np.e],
	"gamma" : 1/np.e,
  "q_I": 0.1,
  "p_0I": 0.01
}

starting_values = { 
	"beta"  : [1/np.e, 1/np.e],
	"gamma" : 1/np.e
}

starting_values = { 
	"beta"  : [1/np.e, 1/np.e],
}

loss_history, param_history, gradients_history = grad_optimisation(y_matrix,
																	N,
																	SIR,
																	parameters_guidance,
																	starting_values,
																	[32],
																	likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate = learning_rate),
                                          														n_grad_steps = n_grad_steps)
                                                                      )


plt.plot(np.stack(loss_history))

plt.show()



np.min(np.stack([loss_history[i][0] for i in np.arange(0, 12000)]))

np.min(np.stack([loss_history[i][0] for i in np.arange(3000, 4000)]))
np.min(np.stack([loss_history[i][0] for i in np.arange(5000, 6000)]))
np.min(np.stack([loss_history[i][0] for i in np.arange(8000, 9000)]))
np.min(np.stack([loss_history[i][0] for i in np.arange(11000, 12000)]))


plt.plot(np.exp(np.stack(param_history['beta'])[0:,0,0]), color = "orange")
plt.plot(np.exp(np.stack(param_history['beta'])[0:,0,1]), color = "darkgreen")
plt.plot(np.exp(np.stack(param_history['gamma'])[0:,0]), color = "red")
plt.plot(np.exp(np.stack(param_history['q_I'])[0:,0]), color = "blue")
plt.plot(np.exp(np.stack(param_history['p_0I'])[0:,0]), color = "purple")

plt.show()


plt.plot(np.stack([gradients_history['beta'][i][0][0] for i in np.arange(0, n_grad_steps)]), color = "orange")
plt.plot(np.stack([gradients_history['beta'][i][0][1] for i in np.arange(0, n_grad_steps)]), color = "darkgreen")
plt.plot(np.stack([gradients_history['gamma'][i][0] for i in np.arange(0, n_grad_steps)]), color = "red")
plt.plot(np.stack([gradients_history['q_I'][i][0] for i in np.arange(0, n_grad_steps)]), color = "blue")
plt.plot(np.stack([gradients_history['p_0I'][i][0] for i in np.arange(0, n_grad_steps)]), color = "purple")

plt.show()





### learning rate scheduler


boundaries = [400, 800, 1200, 1600]
values = [0.1, 0.05, 0.03, 0.02, 0.01]
learning_rate_fn = tf.keras.optimizers.schedules.PiecewiseConstantDecay(boundaries, values)

change, model, cusum, loss, log_likelihoods = epic_single_change(y_matrix,
                                        N = N,
                                        Model = SIR, 
                                        parameter_guidance = parameters_guidance, 
                                        thres = np.Inf,
                                        likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate = learning_rate_fn), 
                                        n_grad_steps = n_grad_steps))


loss_history, param_history, gradients_history = grad_optimisation(y_matrix,
																	N,
																	SIR,
																	parameters_guidance,
																	starting_values,
																	[50],
																	likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate = learning_rate_fn),
                                          														n_grad_steps = n_grad_steps)
                                                                      )


plt.plot(np.stack(loss_history))

plt.show()


cusumExtended = np.append(np.array([0.0], dtype="float32"), np.array(cusum))
D = cusumExtended[1:199] - (cusumExtended[0:198] + cusumExtended[2:200]) / 2
any(abs(D) > 3) # big jumps in the cusum statistic, also covers the beginning

plt.plot(D)
plt.show()


