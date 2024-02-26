import tensorflow as tf
import tensorflow_probability as tfp

import numpy as np

def tf_generate_piecewise_signal(T: int, cpts: tf.int32, betas: tf.float32) -> tf.float32:

    cpts_0T = tf.concat((tf.zeros((tf.shape(cpts)[0], 1), dtype = tf.int32), cpts, T*tf.ones((tf.shape(cpts)[0], 1), dtype = tf.int32)), axis =-1)

    reps = cpts_0T[:,1:] - cpts_0T[:,:-1]

    comb_0 = tf.zeros((T), dtype = tf.float32)

    def body(input, p):

        beta_change  = list(map(lambda b, r: b*tf.ones(r, dtype = tf.float32), betas[p,:], reps[p,:]))
        
        return tf.concat(beta_change, axis = 0)

    return tf.scan(body, tf.range(tf.shape(betas)[0]), initializer = comb_0)


def generate_piecewise_signal(T: int, cpts: tf.float32, betas: tf.float32) -> tf.float32:
    cpts = np.concatenate(([0], cpts, [T]))
    reps = cpts[1:] - cpts[:-1]
    out = list(map(lambda b, r: b*np.ones(r), betas, reps)) 
    out_tens = tf.expand_dims(np.concatenate(out), axis=0)
    return tf.cast(out_tens, dtype=tf.float32)

def SIR_step_0(N, p_0): # shape is the

    X_0 = tfp.distributions.Multinomial(total_count = N, probs = p_0)

    return X_0.sample()

def K_SIR(beta_t, gamma, x):
    
    N = tf.reduce_sum(x, axis = -1)

    prob_SI = 1 - tf.math.exp(-tf.einsum("p,p->p", beta_t, x[...,1]/N))
    prob_IR = 1 - tf.math.exp(-tf.einsum("p,p->p", gamma, tf.ones(tf.shape(x[...,1]))))

    prob_SI = tf.expand_dims(prob_SI, axis = -1)
    prob_IR = tf.expand_dims(prob_IR, axis = -1)

    K_x_row_1 = tf.concat((             1 -  prob_SI  ,                   prob_SI  , tf.zeros(tf.shape(prob_SI)) ), axis = -1)
    K_x_row_2 = tf.concat((tf.zeros(tf.shape(prob_SI)),               1 - prob_IR  ,                   prob_IR   ), axis = -1)
    K_x_row_3 = tf.concat((tf.zeros(tf.shape(prob_SI)), tf.zeros(tf.shape(prob_SI)),  tf.ones(tf.shape(prob_SI)) ), axis = -1)

    return tf.stack((K_x_row_1, K_x_row_2, K_x_row_3), axis = -2)

def SIR_step_t(beta_t, gamma, x_tm1):
    
    K_tm1 = K_SIR(beta_t, gamma, x_tm1)

    multinomial_kernel = tfp.distributions.Multinomial(x_tm1, probs = K_tm1)

    Z_tm1_t = multinomial_kernel.sample()

    return tf.reduce_sum(Z_tm1_t, axis = -2)

def SIR_observe_t(q, x_t):
    
    q_expanded = tf.einsum("pi,pi->pi", tf.ones(tf.shape(x_t)), q  )

    emission_distribution = tfp.distributions.Binomial(x_t, probs = q_expanded)

    return emission_distribution.sample()

@tf.function(jit_compile=True)
def compartmental_model_simulation(p_0, beta, gamma,
                                   q,
                                   N, T):

    x_0 = SIR_step_0(N, p_0)
    y_0 = -10*tf.ones(tf.shape(x_0))

    def body(input, t):

        x_tm1, _ = input

        x_t = SIR_step_t(beta[:,t], gamma, x_tm1)
        y_t = SIR_observe_t(q, x_t)

        return x_t, y_t

    X, Y = tf.scan(body, tf.range(0, T), initializer = (x_0, y_0))

    return tf.concat((tf.expand_dims(x_0, axis = 0), X), axis = 0), Y