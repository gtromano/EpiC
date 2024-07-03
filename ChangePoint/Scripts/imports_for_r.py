import tensorflow as tf
import numpy as np
from model import SIR, SIR_incidence
from likelihoods import PAL, PAL_incidence
from simulate import simulate
from utils import plot_epidemic
from epic import epic, epic_single_change

print("Imported all functions from epic")


def convert_infected_to_matrix(y_infected):
  Y_matrix  = np.column_stack([np.zeros(len(y_infected)), y_infected, np.zeros(len(y_infected))])
  
  Y_matrix = tf.constant(Y_matrix)[:, tf.newaxis, :]
  Y_matrix = tf.cast(Y_matrix, tf.float32)
  return Y_matrix
