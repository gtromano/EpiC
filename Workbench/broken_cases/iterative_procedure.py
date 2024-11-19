
for i in range(10):
  
  parameters_sim = {
      "p_0I"  : 0.001,
      "p_0R"  : 0.0,
      "q_S"   : 0.0,
      "q_I"   : 0.2,
      "q_R"   : 0.0,
      "gamma" : 0.2, 
      "beta"  : True 
  }
  
  changing_params_sim = {
      "beta"  : [0.2, 0.2]
  }

  pop_size = 1e6
  
  X_change, Y_change = simulate(
      Model = SIR,
      parameters_guidance = parameters_sim,
      change_param_values = changing_params_sim,
      cpts=[30],
      T = 200,
      N = pop_size)
  y_matrix = Y_change
  
  plt.figure()
  plt.plot(y_matrix[:,0,1])
  plt.show()
  
    
  parameters_guidance = parameters_sim
  parameters_guidance["gamma"] = False
  parameters_guidance["p_0I"] = False
  parameters_guidance["q_I"] = False


  
  
  max_runs_left = 4
  learning_rate = 0.01
  n_grad_steps = 2000
  plt.figure()
  while max_runs_left >= 1:
    print(max_runs_left)
    # #  THIS IS THE MULTIPLE CHANGES IMPLEMENTATION
    
    change, model, cusum = epic_single_change(y_matrix,
                                            N =N,
                                            Model = SIR, 
                                            parameter_guidance = parameters_guidance, 
                                            thres = np.Inf,
                                            likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate = learning_rate), 
    				   									     n_grad_steps = n_grad_steps))
    
    if np.quantile(cusum, q = .1) < 0:
      print(min(cusum))
      plt.plot(cusum)
      plt.show()
      n_grad_steps *= 1.5
      # learning_rate /= 2
      max_runs_left -= 1
    else:
      break
  
  
  # print(cusum)
  # print(model.export_final_parameters())
  
  
  plt.figure()
  plt.plot(cusum)
  plt.show()
  
  plt.close()
