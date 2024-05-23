import tensorflow as tf
import tensorflow_probability as tfp
import numpy as np

def logit(p):
    return tf.math.log(p/(1-p))