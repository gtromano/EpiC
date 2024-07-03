import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp

import time

import sys
sys.path.append('ChangePoint/Scripts/')
from PAL import *
from synthetic import *

output_path = "ChangePoint/Data/Output/change_test_stat/"
name_sim = "change_test_stat"

# Simulate data
N = 10000 # population of 1000 individuals
p_0 = tf.convert_to_tensor([[0.99, 0.01, 0.0]], dtype = tf.float32) # we have a parameter dimension

T = 200

gamma = tf.convert_to_tensor([0.1], dtype = tf.float32) # again a parameters dimension
q = tf.convert_to_tensor([[0.0, 0.1, 0.0]], dtype = tf.float32) # we have again a parameter dimension

t_star = 0

beta_grid_1 = np.linspace(0.15, 0.3, 20)
beta_grid_2 = np.linspace(0.32, 0.5, 10)
beta_grid_3 = np.linspace(0.55, 1, 10)
beta_grid = np.expand_dims(np.concatenate((beta_grid_1, beta_grid_2, beta_grid_3)), axis = 1)
beta_change_1 = tf.concat((tf.convert_to_tensor(beta_grid, dtype = tf.float32)*tf.ones((1,t_star)), tf.convert_to_tensor(beta_grid, dtype = tf.float32)*tf.ones((1,T-t_star))), axis = 1)

n_simulations = 100
X_nochange, Y_nochange =  compartmental_model_simulation(p_0*tf.ones((len(beta_grid), 1)), beta_change_1, gamma*tf.ones((len(beta_grid))), q*tf.ones((len(beta_grid), 1)), N, T, n_simulations)

# Set a change hakfway in the peak
t_start_grid = tf.cast(tf.reduce_mean(tf.math.argmax(X_nochange[...,1], axis =0), axis =0)/2, dtype = tf.int64)

T_stat_list_list = []

percent_drop = np.linspace(0.1, 0.9, 9)

for perc_index in range(0, 9):

    percentage = percent_drop[perc_index]

    string = ["A drop of "+str(percentage), "\n"]
    f= open(output_path+"Check/"+name_sim+".txt", "a")
    f.writelines(string)
    f.close()

    beta_change_1 = tf.stack([tf.concat((beta_grid[i]*tf.ones(t_start_grid[i]), beta_grid[i]*tf.ones(T-t_start_grid[i])*percentage), axis =0) for i in range(40)])

    n_simulations = 100
    X_change_1, Y_change_1 =  compartmental_model_simulation(p_0*tf.ones((len(beta_grid), 1)), beta_change_1, gamma*tf.ones((len(beta_grid))), q*tf.ones((len(beta_grid), 1)), N, T, n_simulations)


    # Set up optimization
    changes_to_fit = 150

    p_0_opti = tf.expand_dims(tf.convert_to_tensor([[0.99, 0.01, 0.0]], dtype = tf.float32)*tf.ones((changes_to_fit, 1)), axis = 0 )*tf.ones(tf.shape(Y_nochange[0,...,0:1,:]))

    gamma_opti = tf.expand_dims(tf.convert_to_tensor(0.1, dtype = tf.float32)*tf.ones((changes_to_fit)), axis = 0 )*tf.ones(tf.shape(Y_nochange[0,...,0:1,0]))

    q_opti = tf.expand_dims(tf.convert_to_tensor([[0.0, 0.1, 0.0]], dtype = tf.float32)*tf.ones((changes_to_fit, 1)), axis = 0 )*tf.ones(tf.shape(Y_nochange[0,...,0:1,:]))

    def loss_function(log_hat_beta, y_1t):

        lower = tf.expand_dims(1-tf.linalg.band_part(tf.ones((changes_to_fit, T)), 0, -1), axis = 0)
        upper = tf.expand_dims(tf.linalg.band_part(tf.ones((changes_to_fit, T)), 0, -1), axis = 0)

        hat_beta_change = tf.math.exp(log_hat_beta[..., 0:1])*lower + tf.math.exp(log_hat_beta[..., 1:2])*upper

        _, LogLike_optim = compartmental_model_PAL(N, p_0_opti, hat_beta_change, gamma_opti, q_opti, y_1t)

        return -tf.reduce_sum(LogLike_optim, axis = 0)

    # Solve optimization
    T_stat_list = []

    string = ["Start optimization on grid for a drop of "+str(percentage), "\n"]
    f= open(output_path+"Check/"+name_sim+".txt", "a")
    f.writelines(string)
    f.close()

    for i in range(0, 40):

        y_1t = Y_change_1[...,i:i+1,:]

        t_star = 0
        beta_change_1 = tf.concat((tf.convert_to_tensor([beta_grid[i]], dtype = tf.float32)*tf.ones((1,t_star)), tf.convert_to_tensor([beta_grid[i]], dtype = tf.float32)*tf.ones((1,T-t_star))), axis = 1)

        log_hat_beta_1  = tf.math.log(tf.convert_to_tensor(np.random.uniform( beta_grid[i] - beta_grid[i]*0.2,  beta_grid[i] + beta_grid[i]*0.2, (n_simulations, changes_to_fit)), dtype = tf.float32))
        log_hat_beta_2  = tf.math.log(tf.convert_to_tensor(np.random.uniform( beta_grid[i]*percentage - beta_grid[i]*percentage*0.2,  beta_grid[i]*percentage + beta_grid[i]*percentage*0.2, (n_simulations, changes_to_fit)), dtype = tf.float32))

        log_hat_beta = tf.stack((log_hat_beta_1, log_hat_beta_2), axis = 2)
        log_hat_beta = tf.Variable(log_hat_beta)

        optimizer = tf.keras.optimizers.SGD(learning_rate = 0.0001)

        for iter in range(50):
            
            with tf.GradientTape() as tape:
                # Call your likelihood function with the parameters_var and other necessary inputs
                loss = loss_function(log_hat_beta, y_1t)

            # Use TensorFlow's automatic differentiation to compute gradients
            gradients = tape.gradient(loss, [log_hat_beta])
            optimizer.apply_gradients(zip(gradients, [log_hat_beta]))

        loss = loss_function(log_hat_beta, y_1t)
        T_stat = 2*loss.numpy()[:,0] - 2*np.min(loss.numpy(), axis = 1)

        T_stat_list.append(T_stat)

        string = ["--Optimization number "+str(i), "\n"]
        f= open(output_path+"Check/"+name_sim+".txt", "a")
        f.writelines(string)
        f.close()

    T_stat_list_list.append(tf.stack(T_stat_list))

np.save(output_path+"T_stat.npy", np.array(T_stat_list_list))