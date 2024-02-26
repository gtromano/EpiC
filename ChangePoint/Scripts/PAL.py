import tensorflow as tf
import tensorflow_probability as tfp

def poisson_prediction(lambda_tm1, K_lambda_tm1):
    
    return tf.einsum("pi,pij->pj", lambda_tm1, K_lambda_tm1)

def poisson_update(lambda_t_tm1, q, y_t):
    
    lambda_t = y_t + (1 - q)*lambda_t_tm1

    mu_t = q*lambda_t_tm1

    poisson_loglikelihood = tfp.distributions.Poisson( rate = mu_t).log_prob(y_t)

    loglikelihood_increment = tf.reduce_sum(poisson_loglikelihood, axis = -1)

    return lambda_t, loglikelihood_increment

@tf.function
def PAL(N, p_0, cpts, betas, gamma, q, y_1t):
    
    T = tf.shape(y_1t)[0]

    beta_change = tf_generate_piecewise_signal(T, cpts, betas)

    lambda_0 = N*p_0
    initial_likelihood = tf.zeros(tf.shape(lambda_0)[:-1])

    def body(input, t):

        lambda_tm1, _ = input

        K_lambda_tm1 = K_SIR(beta_change[..., t], gamma, lambda_tm1)
        lambda_t_tm1 = poisson_prediction(lambda_tm1, K_lambda_tm1)

        y_t = y_1t[t,...]
        lambda_t, log_likelihood_increment = poisson_update(lambda_t_tm1, q, y_t)

        return lambda_t, log_likelihood_increment

    _, LogLike = tf.scan(body, tf.range(0, T), initializer = (lambda_0, initial_likelihood))

    return tf.reduce_sum(LogLike, axis =0)