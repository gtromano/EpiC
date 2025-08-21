import tensorflow as tf
import tensorflow_probability as tfp 

import numpy as np
import math

from scipy.stats import poisson
from scipy.special import loggamma, factorial, gammaln

# Poisson with Stirling approximation
def logPoisson(x, rate):

	return x-rate + x*(np.log(rate) - np.log(x)) - 0.5*(np.log(2*np.pi) + np.log(x))

a_list   = [1e04, 1e05, 1e06, 1e07, 1e08, 1e09, 1e010]
a_vector = np.array([1e04, 1e05, 1e06, 1e07, 1e08, 1e09, 1e010])
a_tensor = tf.convert_to_tensor(a_vector, tf.float32)

print(poisson.logpmf(a_list, a_list, loc = 0))

print(tfp.distributions.Poisson(rate = a_list).log_prob(a_list))
print(tfp.distributions.Poisson(rate = a_vector).log_prob(a_vector))
print(logPoisson(a_vector, a_vector))

print(poisson.logpmf(a_vector+10, a_vector, loc = 0))
print(logPoisson(a_vector+10, a_vector))



