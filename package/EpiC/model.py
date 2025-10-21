from utils import *
from collections.abc import Iterable
import itertools


# parent model class
class ModelGeneric():
    '''
    params is the dictionary of all the model parameters. 
    Those are accessed through some keys, that will be stored in lists according to the 
    guidance on each parameter. 

    e.g. model.params[YOUR_KEY_HERE]

    Known stationary parameter keys are in known_par_keys
    unknown stationary parameter keys are in statio_par_keys
    unknown changing parameter keys are in change_par_keys

    ** special case ** 
    in case of a simulation, where we have known changing parameter keys, those will 
    be obtained from the function model.simulate() directly, through argument change_param_values

    NOTE: Use python 3.10 as from 3.10 dictionary are ordered and implemented as hash table, so O(1)
    access.
    You can think of a dictionary as an s4 class, or an enviroment in R (hash tables too)
    '''

    def __init__(self, parameters_guidance, N, change_param_values = None) -> None:
        self.change_param_values = change_param_values
        self.params_guidance = parameters_guidance
        self.change_par_keys = [key for key, guidance in parameters_guidance.items() if guidance is True]  
        self.statio_par_keys = [key for key, guidance in parameters_guidance.items() if guidance is False]
        self.known_par_keys =  [key for key, guidance in parameters_guidance.items() if not isinstance(guidance, bool)]
        self.params = {}        # in this dictionary we store the model parameters - use keys as above
        self.N = N # population size


    def choose_param(self, t, cpts, change_param, T):

        cpts_0T = tf.concat((tf.zeros((tf.shape(cpts)[0], 1), dtype = tf.int32), cpts, T*tf.ones((tf.shape(cpts)[0], 1), dtype = tf.int32)), axis =-1)

        mask = tf.logical_and(cpts_0T[:,:-1]<=t, t<cpts_0T[:,1:])

        return tf.reduce_sum(change_param*tf.cast(mask, dtype = tf.float32), axis =1)
    
    # TODO the concat should be done here maybe, as we are preparing for the next change in this moment
    def init_parallel_parameters(self, length_window):

        for key in self.params:
            if tf.shape(tf.shape(self.params[key]))==1: 
                self.params[key] = self.params[key]*tf.ones((length_window))
            else:
                self.params[key] = tf.repeat(self.params[key], repeats = length_window, axis = 0) 

    def accept_change(self, index_hat):
        # this function updates the estimated parameters up to the previous iteration
        # in case a change is detected, e.g.
        for key in self.change_par_keys:
            param_hat = self.params[key][index_hat:(index_hat+1), :]
            self.params[key] = tf.concat((param_hat, param_hat[:, -1:]), axis = 1)
        
        for key in self.statio_par_keys + self.known_par_keys:
            self.params[key] = self.params[key][index_hat:(index_hat+1),...] # A[1:2,...] = A[1:2]

    def reject_change(self, index_hat):
        for key in self.params:
            self.params[key] = self.params[key][index_hat:(index_hat+1),...]
    
    def final_estimation(self, index_hat):
        for key in self.change_par_keys:
            self.params[key] = self.params[key][index_hat, :-1]
        
        for key in self.statio_par_keys + self.known_par_keys:
            self.params[key] = self.params[key][index_hat,...] # A[1:2,...] = A[1:2]

    def remove_change_param(self):
        for key in self.change_par_keys:
            self.params[key] = self.params[key][0:1, :-1]
        
        for key in self.statio_par_keys + self.known_par_keys:
            self.params[key] = self.params[key][0:1,...] # A[1:2,...] = A[1:2]

class CompartmentalModel(ModelGeneric):

    '''

    '''

    def __init__(self, parameters_guidance, N, change_param_values, is_prevalence=True) -> None:
        super().__init__(parameters_guidance, N, change_param_values)

        self.is_prevalence = is_prevalence
        if is_prevalence:
            # assigning the step and observe functions to the prevalence model
            self.step_0 = self.step_0_prevalence
            self.step_t = self.step_t_prevalence
            self.observe_t = self.observe_t_prevalence
            
        else:
            # assigning the step and observe functions to the incidence model
            self.step_0 = self.step_0_incidence
            self.step_t = self.step_t_incidence
            self.observe_t = self.observe_t_incidence


    # initial step of the SIR model
    def step_0_prevalence(self):
        
        X_0 = tfp.distributions.Multinomial(total_count = self.N, probs = self.make_p_0())
        
        return X_0.sample()
    
    def step_t_prevalence(self, x_tm1, t, T, cpts):
        
        K_tm1 = self.make_K(x_tm1, t, T, cpts)

        multinomial_kernel = tfp.distributions.Multinomial(x_tm1, probs = K_tm1)

        Z_tm1_t = multinomial_kernel.sample()

        return tf.reduce_sum(Z_tm1_t, axis = -2)

    def observe_t_prevalence(self, x_t, t, T, cpts):

        emission_distribution = tfp.distributions.Binomial(x_t, probs = self.make_q_prevalence(t, T, cpts))

        return emission_distribution.sample()    
    
    # initial step of the SIR model
    def step_0_incidence(self):
        
        X_0 = tfp.distributions.Multinomial(total_count = self.N, probs = self.make_p_0())
    
        return tf.linalg.diag(X_0.sample())
    
    
    def step_t_incidence(self, Z_tm2_tm1, t, T, cpts):
        
        # x is the expected state
        x_tm1 = tf.reduce_sum(Z_tm2_tm1, axis = -2)

        K_tm1 = self.make_K(x_tm1, t, T, cpts)

        multinomial_kernel = tfp.distributions.Multinomial(x_tm1, probs = K_tm1)

        Z_tm1_t = multinomial_kernel.sample()

        return Z_tm1_t


    def observe_t_incidence(self, Z_tm1_t, t, T, cpts):

        emission_distribution = tfp.distributions.Binomial(Z_tm1_t, probs = self.make_q_incidence(t, T, cpts))

        return emission_distribution.sample()


# inherited model childer (SIR)
class SIR(CompartmentalModel):

    '''
    SIR parameters keys and parameters type, 
    for the initial distribution:
	"p_0R"  : initial probability of being removed, numeric in [0, 1]
	"p_0I"  : initial probability of being infected given being either susceptible or infected, numeric in [0, 1]
    for emission distribution, if prevalence:
	"q_S"   : probability of observing susceptible, numeric in [0, 1]
	"q_I"   : probability of observing infected, numeric in [0, 1]
	"q_R"   : probability of observing removed, numeric in [0, 1]
    for emission distribution, if incidence:
	"q_SI"  : probability of observing new infected, numeric in [0, 1]
	"q_IR"  : probability of observing new removed, numeric in [0, 1]
    for the dynamics:
	"gamma" : recovery rate, tensor, positive numeric (length depending on no of changepoints + 1)
	"beta"  : transmission rate, tensor, positive numeric (length depending on no of changepoints + 1)

    TODO: write a function that checks all were fed in a way or another

    '''

    def __init__(self, parameters_guidance, N, change_param_values, is_prevalence = True, optimisation_parameters_inits = None) -> None:
        super().__init__(parameters_guidance, N, change_param_values, is_prevalence)
        
        # Default values for optimisation parameters
        if optimisation_parameters_inits is None:
            optimisation_parameters_inits = {
                "beta": 1.0/np.exp(1),
                "gamma": 1.0/np.exp(1),
                "q_S": 0.1,
                "q_I": 0.1,
                "q_R": 0.1,
                "q_SI": 0.1,
                "q_IR": 0.1,
                "p_0I": 1/100,
                "p_0R": 1/100
            }
        
        self.optimisation_parameters_inits = optimisation_parameters_inits
        
        self.__known_params_init()
        if change_param_values is not None:
            # here we are in the simulation case
            self.__sim_parameter_init()
        else:
            # here we are in the estimation case
            self.__init_unknown_parameters()

    def init_tuning_procedure(grid, parameter_guidance):
        param_to_optim = parameter_guidance.copy()

        if grid == "model_defaults":
            q_grid = ([x / 100 for x in range(0, 11)] + 
                        [x / 100 for x in range(12, 21, 2)] + 
                        [x / 100 for x in range(25, 61, 5)])
            grid = {}
            for key in parameter_guidance:
                if key in ["q_I", "q_S", "q_R", "q_SI", "q_IR"]:
                    grid[key] = q_grid

            estimating_q = False
            for key in grid:
                if isinstance(param_to_optim[key], bool):
                    estimating_q = True

            if not estimating_q:
                for key in parameter_guidance:
                    if key in ["p_0I", "p_0R"]:
                        grid[key] = q_grid



        # Update grid and parameter guidance as needed
        for key in parameter_guidance:
            if not isinstance(param_to_optim[key], bool):
                grid[key] = param_to_optim[key]

            # The ones that change need to be set to False
            if param_to_optim[key] == True:
                param_to_optim[key] = False

            if not param_to_optim[key] and key in grid.keys():
                if isinstance(grid[key], Iterable):
                    param_to_optim[key] = 0.0

        # Create a list of parameter names and a corresponding list of TensorFlow constants
        param_names = list(grid.keys())
        tensor_list = [tf.constant(grid[key], dtype=tf.float32) for key in param_names]

        # Use tf.meshgrid to generate a grid of combinations, with 'ij' indexing for proper ordering
        meshes = tf.meshgrid(*tensor_list, indexing="ij")

        # Flatten each mesh into a 1-D tensor and stack them so each row is a parameter combination
        flat_meshes = [tf.reshape(m, [-1]) for m in meshes]
        param_combinations_tensor = tf.stack(flat_meshes, axis=1)

        # Convert the parameter combinations using native TensorFlow functions
        # We'll create a new dictionary to store the transformed grid values
        new_grid = {}
        for i, key in enumerate(param_names):
            values = param_combinations_tensor[:, i]
            if key == "beta" or key == "gamma":
                new_grid[key] = tf.math.log(values)
            elif key in ["q_S", "q_I", "q_R", "q_SI", "q_IR"]:
                new_grid[key] = logit(values)
            elif key in ["p_0I", "p_0R"]:
                new_grid[key] = logit(values)
            else:
                raise KeyError("Some parameters are not allowed in SIR.")

        return new_grid, param_to_optim

    def __known_params_init(self):
        for key in self.known_par_keys:
            if key == "beta" or key == "gamma":
                # TODO: add a check that the parameter guidance is of length 1
                self.params[key] = tf.math.log(tf.convert_to_tensor([self.params_guidance[key]], dtype = tf.float32))
            elif key == "q_S" or key == "q_I"  or key == "q_R"  or key == "q_SI"  or key == "q_IR":
                self.params[key] = logit(tf.convert_to_tensor([self.params_guidance[key]], dtype = tf.float32))
            elif key == "p_0I" or key == "p_0R":
                # if np.sum(self.params_guidance[key]) != 1:
                #     raise KeyError("'p' vector needs to sum to 1")
                self.params[key] = logit(tf.convert_to_tensor([self.params_guidance[key]], dtype = tf.float32))
            else:
                raise KeyError("Some parameters are not allowed in SIR.")

    def __sim_parameter_init(self):
        # sampling the changing parameters
        for key in self.change_par_keys:
            if key == "beta" or key == "gamma":
                self.params[key] = tf.math.log(tf.convert_to_tensor([self.change_param_values[key]], dtype = tf.float32))
            elif key == "q_S" or key == "q_I"  or key == "q_R"  or key == "q_SI"  or key == "q_IR":
                self.params[key] = logit(tf.convert_to_tensor([self.change_param_values[key]], dtype = tf.float32))
            else:
                raise KeyError("Some parameters are not allowed in SIR.")

 
    def __init_unknown_parameters(self):
        # sampling the changing parameters
        for key in self.change_par_keys:
            if key == "beta" or key == "gamma":
                # sample is drawn from a normal since it's on an unconstrained (log) scale
                # 2 is for the pre-change and post-change param
                # self.params[key] = tfp.distributions.Normal(loc = 0.0, scale = 0.2).sample((1, 2)) # reduced the variability here from 1 to 0.2
                self.params[key] = tf.math.log(tf.convert_to_tensor([[self.optimisation_parameters_inits[key], self.optimisation_parameters_inits[key]]], dtype=tf.float32))

            elif key == "q_S" or key == "q_I"  or key == "q_R"  or key == "q_SI"  or key == "q_IR" or key == "p_0I" or key == "p_0R":
                self.params[key] = logit(tf.convert_to_tensor([[self.optimisation_parameters_inits[key], self.optimisation_parameters_inits[key]]], dtype = tf.float32))
                
            else:
                raise KeyError("Some parameters are not allowed in SIR.")
        
        # sampling the stationary parameters
        for key in self.statio_par_keys:
            if key == "beta" or key == "gamma":
                self.params[key] =  tf.math.log(tf.convert_to_tensor([self.optimisation_parameters_inits[key]], dtype = tf.float32))
                
            elif key == "q_S" or key == "q_I"  or key == "q_R"  or key == "q_SI"  or key == "q_IR" or key == "p_0I" or key == "p_0R":
                self.params[key] = logit(tf.convert_to_tensor([self.optimisation_parameters_inits[key]], dtype = tf.float32))
                
            else:
                raise KeyError("Some parameters are not allowed in SIR.")



    def import_parameters(self, parameters_initialization):

        for key in parameters_initialization.keys():
            if key == "beta" or key == "gamma":
                self.params[key] = tf.math.log(tf.convert_to_tensor([parameters_initialization[key]], dtype = tf.float32))
            elif key == "q_S" or key == "q_I" or key == "q_R":
                self.params[key] = logit(tf.convert_to_tensor([parameters_initialization[key]], dtype = tf.float32))
            elif key == "p_0I" or key == "p_0R":
                self.params[key] = logit(tf.convert_to_tensor([parameters_initialization[key]], dtype = tf.float32))
            
    def export_final_parameters(self):
        out_dict = {}
        for key, value in self.params.items():
            if key == "beta" or key == "gamma":
                out_dict[key] = tf.exp(value).numpy()
            else:
                out_dict[key] = tf.math.sigmoid(value).numpy()
        return(out_dict)

    def make_p_0(self):

        p_0S = tf.expand_dims((1 - tf.math.sigmoid(self.params["p_0R"]))*(1 - tf.math.sigmoid(self.params["p_0I"])), axis = -1)
        p_0I = tf.expand_dims((1 - tf.math.sigmoid(self.params["p_0R"]))*tf.math.sigmoid(self.params["p_0I"]), axis = -1)
        p_0R = tf.expand_dims(tf.math.sigmoid(self.params["p_0R"]), axis = -1)
        
        return tf.concat((p_0S, p_0I, p_0R), axis = -1)

    def make_K(self, x, t, T, cpts):

        norm_N = tf.reduce_sum(x, axis = -1)

        if self.params_guidance["beta"] is True:
            beta_t = self.choose_param(t, cpts, tf.math.exp(self.params['beta']), T)
            prob_SI = 1 - tf.math.exp(-tf.einsum("p,p->p", beta_t, x[...,1]/norm_N))
        else:
            prob_SI = 1 - tf.math.exp(-tf.einsum("p,p->p", tf.math.exp(self.params['beta']), x[...,1]/norm_N))

        if self.params_guidance["gamma"] is True:
            gamma_t = self.choose_param(t, cpts, tf.math.exp(self.params['gamma']), T)
            prob_IR = 1 - tf.math.exp(-tf.einsum("p,p->p", gamma_t, tf.ones(tf.shape(x[...,1]))))
        else:
            prob_IR = 1 - tf.math.exp(-tf.einsum("p,p->p", tf.math.exp(self.params['gamma']), tf.ones(tf.shape(x[...,1]))))

        prob_SI = tf.expand_dims(prob_SI, axis = -1)
        prob_IR = tf.expand_dims(prob_IR, axis = -1)

        K_x_row_1 = tf.concat((             1 -  prob_SI  ,                   prob_SI  , tf.zeros(tf.shape(prob_SI)) ), axis = -1)
        K_x_row_2 = tf.concat((tf.zeros(tf.shape(prob_SI)),               1 - prob_IR  ,                   prob_IR   ), axis = -1)
        K_x_row_3 = tf.concat((tf.zeros(tf.shape(prob_SI)), tf.zeros(tf.shape(prob_SI)),  tf.ones(tf.shape(prob_SI)) ), axis = -1)

        return tf.stack((K_x_row_1, K_x_row_2, K_x_row_3), axis = -2)
    
    def make_q_prevalence(self, t, T, cpts):
        # If t, T, cpts are provided, allow for time-varying q_S, q_I, q_R
        def get_param(key):
            if self.params_guidance[key] is True:
                return tf.expand_dims(
                    self.choose_param(t, cpts, tf.math.sigmoid(self.params[key]), T),
                    axis=-1
                )
            else:
                return tf.expand_dims(tf.math.sigmoid(self.params[key]), axis=-1)

        q_S = get_param("q_S")
        q_I = get_param("q_I")
        q_R = get_param("q_R")

        return tf.concat((q_S, q_I, q_R), axis=-1)
    
    def make_q_incidence(self, t, T, cpts):

        # If t, T, cpts are provided, allow for time-varying q_S, q_I, q_R
        def get_param(key):
            if self.params_guidance[key] is True:
                return tf.expand_dims(tf.expand_dims(
                    self.choose_param(t, cpts, tf.math.sigmoid(self.params[key]), T),
                    axis=-1
                ), axis=-1)
            else:
                return tf.expand_dims(tf.expand_dims(tf.math.sigmoid(self.params[key]), axis=-1), axis=-1)

        zero = tf.zeros((tf.shape(tf.math.sigmoid(self.params["q_SI"]))[0],1,1))
        q_SI = get_param("q_SI")
        q_IR = get_param("q_IR")
    
        Q_row_1 = tf.concat(( zero, q_SI, zero), axis = -1)
        Q_row_2 = tf.concat(( zero, zero, q_IR), axis = -1)
        Q_row_3 = tf.concat(( zero, zero, zero), axis = -1)
        
        return tf.concat((Q_row_1, Q_row_2, Q_row_3), axis =-2)


# inherited model childer (SIR)
class SEIR(CompartmentalModel):

    '''
    SEIR parameters keys and parameters type, 
    for the initial distribution:
	"p_0R"  : initial probability of being removed, numeric in [0, 1]
	"p_0I"  : initial probability of being infected given being either susceptible or infected, numeric in [0, 1]
    for emission distribution, if prevalence:
	"q_S"   : probability of observing susceptible, numeric in [0, 1]
    	"q_E"   : probability of observing exposed, numeric in [0, 1]
	"q_I"   : probability of observing infected, numeric in [0, 1]
	"q_R"   : probability of observing removed, numeric in [0, 1]
    for emission distribution, if incidence:
	"q_SE"  : probability of observing new exposed, numeric in [0, 1]
    	"q_EI"  : probability of observing new infected, numeric in [0, 1]
	"q_IR"  : probability of observing new removed, numeric in [0, 1]
    for the dynamics:
	"gamma" : recovery rate, tensor, positive numeric (length depending on no of changepoints + 1)
	"rho"   : latent period rate, tensor, positive numeric (length depending on no of changepoints + 1)
	"beta"  : transmission rate, tensor, positive numeric (length depending on no of changepoints + 1)

    TODO: write a function that checks all were fed in a way or another

    '''

    def __init__(self, parameters_guidance, N, change_param_values, is_prevalence = True, optimisation_parameters_inits = None) -> None:
        super().__init__(parameters_guidance, N, change_param_values, is_prevalence)
        
        # Default values for optimisation parameters
        if optimisation_parameters_inits is None:
            optimisation_parameters_inits = {
                "beta": 1.0/np.exp(1),
                "rho": 1.0/np.exp(1),
                "gamma": 1.0/np.exp(1),
                "q_S": 0.1,
                "q_E": 0.1,
                "q_I": 0.1,
                "q_R": 0.1,
                "q_SE": 0.1,
                "q_EI": 0.1,
                "q_IR": 0.1,
                "p_0E": 1/100,
                "p_0I": 1/100,
                "p_0R": 1/100
            }
        
        self.optimisation_parameters_inits = optimisation_parameters_inits
        
        self.__known_params_init()
        if change_param_values is not None:
            # here we are in the simulation case
            self.__sim_parameter_init()
        else:
            # here we are in the estimation case
            self.__init_unknown_parameters()

    def init_tuning_procedure(grid, parameter_guidance):
        param_to_optim = parameter_guidance.copy()

        if grid == "model_defaults":
            q_grid = ([x / 100 for x in range(0, 11)] + 
                        [x / 100 for x in range(12, 21, 2)] + 
                        [x / 100 for x in range(25, 61, 5)])
            grid = {}
            for key in parameter_guidance:
                if key in ["q_S", "q_E", "q_I", "q_R", "q_SE", "q_EI", "q_IR"]:
                    grid[key] = q_grid

            estimating_q = False
            for key in grid:
                if isinstance(param_to_optim[key], bool):
                    estimating_q = True

            if not estimating_q:
                for key in parameter_guidance:
                    if key in ["p_0I", "p_0R", "p_0E"]:
                        grid[key] = q_grid



        # Update grid and parameter guidance as needed
        for key in parameter_guidance:
            if not isinstance(param_to_optim[key], bool):
                grid[key] = param_to_optim[key]

            # The ones that change need to be set to False
            if param_to_optim[key] == True:
                param_to_optim[key] = False

            if not param_to_optim[key] and key in grid.keys():
                if isinstance(grid[key], Iterable):
                    param_to_optim[key] = 0.0

        # Create a list of parameter names and a corresponding list of TensorFlow constants
        param_names = list(grid.keys())
        tensor_list = [tf.constant(grid[key], dtype=tf.float32) for key in param_names]

        # Use tf.meshgrid to generate a grid of combinations, with 'ij' indexing for proper ordering
        meshes = tf.meshgrid(*tensor_list, indexing="ij")

        # Flatten each mesh into a 1-D tensor and stack them so each row is a parameter combination
        flat_meshes = [tf.reshape(m, [-1]) for m in meshes]
        param_combinations_tensor = tf.stack(flat_meshes, axis=1)

        # Convert the parameter combinations using native TensorFlow functions
        # We'll create a new dictionary to store the transformed grid values
        new_grid = {}
        for i, key in enumerate(param_names):
            values = param_combinations_tensor[:, i]
            if key == "beta" or key == "rho" or key == "gamma":
                new_grid[key] = tf.math.log(values)
            elif key in ["q_S", "q_E", "q_I", "q_R", "q_SE", "q_EI", "q_IR"]:
                new_grid[key] = logit(values)
            elif key in ["p_0I", "p_0R", "p_0E"]:
                new_grid[key] = logit(values)
            else:
                raise KeyError("Some parameters are not allowed in SEIR.")

        return new_grid, param_to_optim

    def __known_params_init(self):
        for key in self.known_par_keys:
            if key == "beta" or key == "rho" or key == "gamma":
                # TODO: add a check that the parameter guidance is of length 1
                self.params[key] = tf.math.log(tf.convert_to_tensor([self.params_guidance[key]], dtype = tf.float32))
            elif (key == "q_S" or key == "q_E" or key == "q_I" or key == "q_R"  
                  or key == "q_SE" or key == "q_EI" or key == "q_IR"):
                self.params[key] = logit(tf.convert_to_tensor([self.params_guidance[key]], dtype = tf.float32))
            elif key == "p_0E" or key == "p_0I" or key == "p_0R":
                # if np.sum(self.params_guidance[key]) != 1:
                #     raise KeyError("'p' vector needs to sum to 1")
                self.params[key] = logit(tf.convert_to_tensor([self.params_guidance[key]], dtype = tf.float32))
            else:
                raise KeyError("Some parameters are not allowed in SEIR.")

    def __sim_parameter_init(self):
        # sampling the changing parameters
        for key in self.change_par_keys:
            if key == "beta" or key == "rho" or key == "gamma":
                self.params[key] = tf.math.log(tf.convert_to_tensor([self.change_param_values[key]], dtype = tf.float32))
            elif key in ["q_S", "q_E", "q_I", "q_R", "q_SE", "q_EI", "q_IR"]:
                self.params[key] = logit(tf.convert_to_tensor([self.change_param_values[key]], dtype = tf.float32))
            else:
                raise KeyError("Some parameters are not allowed in SEIR.")

 
    def __init_unknown_parameters(self):
        # sampling the changing parameters
        for key in self.change_par_keys:
            if key == "beta" or key == "gamma" or key == "rho":
                # sample is drawn from a normal since it's on an unconstrained (log) scale
                # 2 is for the pre-change and post-change param
                # self.params[key] = tfp.distributions.Normal(loc = 0.0, scale = 0.2).sample((1, 2)) # reduced the variability here from 1 to 0.2
                self.params[key] = tf.math.log(tf.convert_to_tensor([[self.optimisation_parameters_inits[key], self.optimisation_parameters_inits[key]]], dtype=tf.float32))
            elif key in ["q_S", "q_E", "q_I", "q_R", "q_SE", "q_EI", "q_IR"]:
                self.params[key] = logit(tf.convert_to_tensor([[self.optimisation_parameters_inits[key], self.optimisation_parameters_inits[key]]], dtype = tf.float32))
            else:
                raise KeyError("Some parameters are not allowed in SIR.")
        
        # sampling the stationary parameters
        for key in self.statio_par_keys:
            if key in ["beta", "gamma", "rho"]:
                self.params[key] =  tf.math.log(tf.convert_to_tensor([self.optimisation_parameters_inits[key]], dtype = tf.float32))
            elif key in ["q_S", "q_E", "q_I", "q_R", "q_SE", "q_EI", "q_IR", "p_0E", "p_0I", "p_0R"]:
                self.params[key] = logit(tf.convert_to_tensor([self.optimisation_parameters_inits[key]], dtype = tf.float32))
            else:
                raise KeyError("Some parameters are not allowed in SEIR.")
            
    def import_parameters(self, parameters_initialization):

        for key in parameters_initialization.keys():
            if key == "beta" or key == "gamma" or key == "rho":
                self.params[key] = tf.math.log(tf.convert_to_tensor([parameters_initialization[key]], dtype = tf.float32))
            elif (key == "q_S" or key == "q_E" or key == "q_I" or key == "q_R"  
                  or key == "q_SE" or key == "q_EI" or key == "q_IR"):
                self.params[key] = logit(tf.convert_to_tensor([parameters_initialization[key]], dtype = tf.float32))
            elif key == "p_0E" or key == "p_0I" or key == "p_0R":
                self.params[key] = logit(tf.convert_to_tensor([parameters_initialization[key]], dtype = tf.float32))
                
    def export_final_parameters(self):
        out_dict = {}
        for key, value in self.params.items():
            if key == "beta" or key == "rho" or key == "gamma":
                out_dict[key] = tf.exp(value).numpy()
            else:
                out_dict[key] = tf.math.sigmoid(value).numpy()
        return(out_dict)

    def make_p_0(self):

        p_0S = tf.expand_dims((1 - tf.math.sigmoid(self.params["p_0R"]))*(1 - tf.math.sigmoid(self.params["p_0I"]))*(1 - tf.math.sigmoid(self.params["p_0E"])), axis = -1)
        p_0E = tf.expand_dims((1 - tf.math.sigmoid(self.params["p_0R"]))*(1 - tf.math.sigmoid(self.params["p_0I"]))*tf.math.sigmoid(self.params["p_0E"]), axis = -1)
        p_0I = tf.expand_dims((1 - tf.math.sigmoid(self.params["p_0R"]))*tf.math.sigmoid(self.params["p_0I"]), axis = -1)
        p_0R = tf.expand_dims(tf.math.sigmoid(self.params["p_0R"]), axis = -1)
        
        return tf.concat((p_0S, p_0E, p_0I, p_0R), axis = -1)

    def make_K(self, x, t, T, cpts):

        norm_N = tf.reduce_sum(x, axis = -1)

        if self.params_guidance["beta"] is True:
            beta_t = self.choose_param(t, cpts, tf.math.exp(self.params['beta']), T)
            prob_SE = 1 - tf.math.exp(-tf.einsum("p,p->p", beta_t, x[...,2]/norm_N))
        else:
            prob_SE = 1 - tf.math.exp(-tf.einsum("p,p->p", tf.math.exp(self.params['beta']), x[...,2]/norm_N))
            
        if self.params_guidance["rho"] is True:
            rho_t = self.choose_param(t, cpts, tf.math.exp(self.params['rho']), T)
            prob_EI = 1 - tf.math.exp(-tf.einsum("p,p->p", rho_t, tf.ones(tf.shape(x[...,1]))))
        else:
            prob_EI = 1 - tf.math.exp(-tf.einsum("p,p->p", tf.math.exp(self.params['rho']), tf.ones(tf.shape(x[...,1]))))

        if self.params_guidance["gamma"] is True:
            gamma_t = self.choose_param(t, cpts, tf.math.exp(self.params['gamma']), T)
            prob_IR = 1 - tf.math.exp(-tf.einsum("p,p->p", gamma_t, tf.ones(tf.shape(x[...,1]))))
        else:
            prob_IR = 1 - tf.math.exp(-tf.einsum("p,p->p", tf.math.exp(self.params['gamma']), tf.ones(tf.shape(x[...,1]))))

        prob_SE = tf.expand_dims(prob_SE, axis = -1)
        prob_EI = tf.expand_dims(prob_EI, axis = -1)
        prob_IR = tf.expand_dims(prob_IR, axis = -1)

        K_x_row_1 = tf.concat((             1 -  prob_SE  ,                   prob_SE  , tf.zeros(tf.shape(prob_SE)), tf.zeros(tf.shape(prob_SE)) ), axis = -1)
        K_x_row_2 = tf.concat((tf.zeros(tf.shape(prob_SE)),               1 - prob_EI  ,                   prob_EI  , tf.zeros(tf.shape(prob_SE)) ), axis = -1)
        K_x_row_3 = tf.concat((tf.zeros(tf.shape(prob_SE)), tf.zeros(tf.shape(prob_SE)),               1 - prob_IR  ,                   prob_IR   ), axis = -1)
        K_x_row_4 = tf.concat((tf.zeros(tf.shape(prob_SE)), tf.zeros(tf.shape(prob_SE)), tf.zeros(tf.shape(prob_SE)),  tf.ones(tf.shape(prob_SE)) ), axis = -1)

        return tf.stack((K_x_row_1, K_x_row_2, K_x_row_3, K_x_row_4), axis = -2)
        
    
    def make_q_prevalence(self, t, T, cpts):

        def get_param(key):
            if self.params_guidance[key] is True:
                return tf.expand_dims(
                    self.choose_param(t, cpts, tf.math.sigmoid(self.params[key]), T),
                    axis=-1
                )
            else:
                return tf.expand_dims(tf.math.sigmoid(self.params[key]), axis=-1)

        q_S = get_param("q_S")
        q_E = get_param("q_E")
        q_I = get_param("q_I")
        q_R = get_param("q_R")

        return tf.concat((q_S, q_E, q_I, q_R), axis=-1)


    def make_q_incidence(self, t, T, cpts):

        def get_param(key):
            if self.params_guidance[key] is True:
                return tf.expand_dims(tf.expand_dims(
                    self.choose_param(t, cpts, tf.math.sigmoid(self.params[key]), T),
                    axis=-1
                ), axis=-1)
            else:
                return tf.expand_dims(tf.expand_dims(tf.math.sigmoid(self.params[key]), axis=-1), axis=-1)

        zero = tf.zeros((tf.shape(tf.math.sigmoid(self.params["q_SE"]))[0],1,1))
        q_SE = get_param("q_SE")
        q_EI = get_param("q_EI")
        q_IR = get_param("q_IR")
    
        Q_row_1 = tf.concat(( zero, q_SE, zero, zero), axis = -1)
        Q_row_2 = tf.concat(( zero, zero, q_EI, zero), axis = -1)
        Q_row_3 = tf.concat(( zero, zero, zero, q_IR), axis = -1)
        Q_row_4 = tf.concat(( zero, zero, zero, zero), axis = -1)
        
        return tf.concat((Q_row_1, Q_row_2, Q_row_3, Q_row_4), axis =-2)
    


# inherited model childer (SIR)
class SEIRAH(CompartmentalModel):

    '''
    SEIIRR parameters keys and parameters type, 
    for the initial distribution:
	"p_0H"  : initial probability of being H, numeric in [0, 1]
	"p_0A"  : initial probability of being A given it is not H, numeric in [0, 1]
	"p_0R"  : initial probability of being R given it is not A,H, numeric in [0, 1]
	"p_0I"  : initial probability of being I given it is not A,H,R, numeric in [0, 1]
	"p_0E"  : initial probability of being E given it is not A,H,R,I, numeric in [0, 1]
    for emission distribution, if prevalence:
	"q_S"   : probability of observing susceptible, numeric in [0, 1]
    	"q_E"   : probability of observing exposed, numeric in [0, 1]
	"q_I"   : probability of observing infected, numeric in [0, 1]
	"q_R"   : probability of observing removed, numeric in [0, 1]
	"q_A"   : probability of observing asymptomatic, numeric in [0, 1]
	"q_H"   : probability of observing healed, numeric in [0, 1]
    for emission distribution, if incidence: not available
    for the dynamics:
	"gamma_R" : recovery rate asympt, tensor, positive numeric (length depending on no of changepoints + 1)
	"gamma_H" : recovery rate sympt, tensor, positive numeric (length depending on no of changepoints + 1)
	"rho"   : latent period rate, tensor, positive numeric (length depending on no of changepoints + 1)
	"p_A"   : prob of becoming asymptomatic, tensor, numeric in [0, 1] (length depending on no of changepoints + 1)
	"delta"   : rate of becoming symptomatic from asymptomatic, tensor, positive numeric (length depending on no of changepoints + 1)
	"beta_A"  : transmission rate, tensor, positive numeric (length depending on no of changepoints + 1)
	"beta_I"  : transmission rate, tensor, positive numeric (length depending on no of changepoints + 1)

    TODO: write a function that checks all were fed in a way or another

    '''

    def __init__(self, parameters_guidance, N, change_param_values, is_prevalence = True, optimisation_parameters_inits = None) -> None:
        super().__init__(parameters_guidance, N, change_param_values, is_prevalence)
        
        # Default values for optimisation parameters
        if optimisation_parameters_inits is None:
            optimisation_parameters_inits = {
                "beta_A": 1.0/np.exp(1),
                "beta_I": 1.0/np.exp(1),
                "rho": 1.0/np.exp(1),
                "p_A":0.5,
                "delta":1.0/np.exp(1),
                "gamma_H":1.0/np.exp(1),
                "gamma_R":1.0/np.exp(1),
                "q_S": 0.1,
                "q_E": 0.1,
                "q_I": 0.1,
                "q_R": 0.1,
                "q_H": 0.1,
                "q_A": 0.1,
                "p_0E": 1/100,
                "p_0I": 1/100,
                "p_0R": 1/100,
                "p_0H": 1/100,
                "p_0A": 1/100
            }
        
        self.optimisation_parameters_inits = optimisation_parameters_inits
        
        self.__known_params_init()
        if change_param_values is not None:
            # here we are in the simulation case
            self.__sim_parameter_init()
        else:
            # here we are in the estimation case
            self.__init_unknown_parameters()

    def init_tuning_procedure(grid, parameter_guidance):
        param_to_optim = parameter_guidance.copy()

        if grid == "model_defaults":
            q_grid = ([x / 100 for x in range(0, 11)] + 
                        [x / 100 for x in range(12, 21, 2)] + 
                        [x / 100 for x in range(25, 61, 5)])
            grid = {}
            for key in parameter_guidance:
                if key in ["q_S", "q_E", "q_I", "q_R", "q_H", "q_A"]:
                    grid[key] = q_grid

            estimating_q = False
            for key in grid:
                if isinstance(param_to_optim[key], bool):
                    estimating_q = True

            if not estimating_q:
                for key in parameter_guidance:
                    if key in ["p_0E", "p_0I", "p_0R", "p_0H", "p_0A"]:
                        grid[key] = q_grid



        # Update grid and parameter guidance as needed
        for key in parameter_guidance:
            if not isinstance(param_to_optim[key], bool):
                grid[key] = param_to_optim[key]

            # The ones that change need to be set to False
            if param_to_optim[key] == True:
                param_to_optim[key] = False

            if not param_to_optim[key] and key in grid.keys():
                if isinstance(grid[key], Iterable):
                    param_to_optim[key] = 0.0

        # Create a list of parameter names and a corresponding list of TensorFlow constants
        param_names = list(grid.keys())
        tensor_list = [tf.constant(grid[key], dtype=tf.float32) for key in param_names]

        # Use tf.meshgrid to generate a grid of combinations, with 'ij' indexing for proper ordering
        meshes = tf.meshgrid(*tensor_list, indexing="ij")

        # Flatten each mesh into a 1-D tensor and stack them so each row is a parameter combination
        flat_meshes = [tf.reshape(m, [-1]) for m in meshes]
        param_combinations_tensor = tf.stack(flat_meshes, axis=1)

        # Convert the parameter combinations using native TensorFlow functions
        # We'll create a new dictionary to store the transformed grid values
        new_grid = {}
        for i, key in enumerate(param_names):
            values = param_combinations_tensor[:, i]
            if key == "beta_A" or key == "beta_I" or key == "rho" or key == "delta" or key == "gamma_H" or key == "gamma_R":
                new_grid[key] = tf.math.log(values)
            elif key in ["q_S", "q_E", "q_I", "q_R", "q_H", "q_A", "p_A"]:
                new_grid[key] = logit(values)
            elif key in ["p_0E", "p_0I", "p_0R", "p_0H", "p_0A"]:
                new_grid[key] = logit(values)
            else:
                raise KeyError("Some parameters are not allowed in SEIRAH.")

        return new_grid, param_to_optim

    def __known_params_init(self):
        for key in self.known_par_keys:
            if key == "beta_A" or key == "beta_I" or key == "rho" or key == "delta" or key == "gamma_H" or key == "gamma_R":
                # TODO: add a check that the parameter guidance is of length 1
                self.params[key] = tf.math.log(tf.convert_to_tensor([self.params_guidance[key]], dtype = tf.float32))
            elif key in ["q_S", "q_E", "q_I", "q_R", "q_H", "q_A", "p_A"]:
                self.params[key] = logit(tf.convert_to_tensor([self.params_guidance[key]], dtype = tf.float32))
            elif key in ["p_0E", "p_0I", "p_0R", "p_0H", "p_0A"]:
                # if np.sum(self.params_guidance[key]) != 1:
                #     raise KeyError("'p' vector needs to sum to 1")
                self.params[key] = logit(tf.convert_to_tensor([self.params_guidance[key]], dtype = tf.float32))
            else:
                raise KeyError("Some parameters are not allowed in SEIRAH.")

    def __sim_parameter_init(self):
        # sampling the changing parameters
        for key in self.change_par_keys:
            if key == "beta_A" or key == "beta_I" or key == "rho" or key == "delta" or key == "gamma_H" or key == "gamma_R":
                self.params[key] = tf.math.log(tf.convert_to_tensor([self.change_param_values[key]], dtype = tf.float32))
            elif key in ["q_S", "q_E", "q_I", "q_R", "q_H", "q_A", "p_A"]:
                self.params[key] = logit(tf.convert_to_tensor([self.change_param_values[key]], dtype = tf.float32))
            else:
                raise KeyError("Some parameters are not allowed in SEIRAH.")

 
    def __init_unknown_parameters(self):
        # sampling the changing parameters
        for key in self.change_par_keys:
            if key == "beta_A" or key == "beta_I" or key == "rho" or key == "delta" or key == "gamma_H" or key == "gamma_R":
                # sample is drawn from a normal since it's on an unconstrained (log) scale
                # 2 is for the pre-change and post-change param
                # self.params[key] = tfp.distributions.Normal(loc = 0.0, scale = 0.2).sample((1, 2)) # reduced the variability here from 1 to 0.2
                self.params[key] = tf.math.log(tf.convert_to_tensor([[self.optimisation_parameters_inits[key], self.optimisation_parameters_inits[key]]], dtype=tf.float32))
            elif key in ["q_S", "q_E", "q_I", "q_R", "q_H", "q_A", "p_A"]:
                self.params[key] = logit(tf.convert_to_tensor([[self.optimisation_parameters_inits[key], self.optimisation_parameters_inits[key]]], dtype = tf.float32))
            else:
                raise KeyError("Some parameters are not allowed in SEIRAH.")
        
        # sampling the stationary parameters
        for key in self.statio_par_keys:
            if key in ["beta_A", "beta_I", "rho", "delta", "gamma_H", "gamma_R"]:
                self.params[key] =  tf.math.log(tf.convert_to_tensor([self.optimisation_parameters_inits[key]], dtype = tf.float32))
            elif key in ["q_S", "q_E", "q_I", "q_R", "q_H", "q_A", "p_A", "p_0E", "p_0I", "p_0R", "p_0H", "p_0A"]:
                self.params[key] = logit(tf.convert_to_tensor([self.optimisation_parameters_inits[key]], dtype = tf.float32))
            else:
                raise KeyError("Some parameters are not allowed in SEIRAH.")
            
    def import_parameters(self, parameters_initialization):

        for key in parameters_initialization.keys():
            if key in ["beta_A", "beta_I", "rho", "delta", "gamma_H", "gamma_R"]:
                self.params[key] = tf.math.log(tf.convert_to_tensor([parameters_initialization[key]], dtype = tf.float32))
            elif key in ["q_S", "q_E", "q_I", "q_R", "q_H", "q_A", "p_A"]:
                self.params[key] = logit(tf.convert_to_tensor([parameters_initialization[key]], dtype = tf.float32))
            elif key in ["p_0E", "p_0I", "p_0R", "p_0H", "p_0A"]:
                self.params[key] = logit(tf.convert_to_tensor([parameters_initialization[key]], dtype = tf.float32))
                
    def export_final_parameters(self):
        out_dict = {}
        for key, value in self.params.items():
            if key in ["beta_A", "beta_I", "rho", "delta", "gamma_R", "gamma_H"]:
                out_dict[key] = tf.exp(value).numpy()
            else:
                out_dict[key] = tf.math.sigmoid(value).numpy()
        return(out_dict)

    def make_p_0(self):
        
        prob_0H = tf.math.sigmoid(self.params["p_0H"])
        prob_0A = tf.math.sigmoid(self.params["p_0A"])
        prob_0R = tf.math.sigmoid(self.params["p_0R"])
        prob_0I = tf.math.sigmoid(self.params["p_0I"])
        prob_0E = tf.math.sigmoid(self.params["p_0E"])
        
        p_0H = prob_0H
        p_0A = (1 - prob_0H)*prob_0A
        p_0R = (1 - prob_0H)*(1 - prob_0A)*prob_0R
        p_0I = (1 - prob_0H)*(1 - prob_0A)*(1 - prob_0R)*prob_0I
        p_0E = (1 - prob_0H)*(1 - prob_0A)*(1 - prob_0R)*(1 - prob_0I)*prob_0E
        p_0S = (1 - prob_0H)*(1 - prob_0A)*(1 - prob_0R)*(1 - prob_0I)*(1 - prob_0E)
        
        return tf.concat((tf.expand_dims(p_0S, axis = -1), 
                          tf.expand_dims(p_0E, axis = -1), 
              		  tf.expand_dims(p_0I, axis = -1), 
          		  tf.expand_dims(p_0R, axis = -1), 
      			  tf.expand_dims(p_0A, axis = -1), 
      			  tf.expand_dims(p_0H, axis = -1)), axis = -1)

    def make_K(self, x, t, T, cpts):

        norm_N = tf.reduce_sum(x, axis = -1)

        if self.params_guidance["beta_A"] is True:
            beta_A_t = self.choose_param(t, cpts, tf.math.exp(self.params['beta_A']), T)
            pressure_from_A = tf.einsum("p,p->p", beta_A_t, x[...,4]/norm_N)
            
        else:
            pressure_from_A = tf.einsum("p,p->p", tf.math.exp(self.params['beta_A']), x[...,4]/norm_N)
            
        if self.params_guidance["beta_I"] is True:
            beta_I_t = self.choose_param(t, cpts, tf.math.exp(self.params['beta_I']), T)
            pressure_from_I = tf.einsum("p,p->p", beta_I_t, x[...,2]/norm_N)
        
        else:
            pressure_from_I = tf.einsum("p,p->p", tf.math.exp(self.params['beta_I']), x[...,2]/norm_N)
                
        prob_SE = 1 - tf.math.exp(-(pressure_from_I + pressure_from_A) )
            
        if self.params_guidance["rho"] is True:
            rho_t = self.choose_param(t, cpts, tf.math.exp(self.params['rho']), T)
            p_A_t = self.choose_param(t, cpts, tf.math.sigmoid(self.params['p_A']), T)
            prob_EI = (1 - p_A_t)*(1 - tf.math.exp(-tf.einsum("p,p->p", rho_t, tf.ones(tf.shape(x[...,1])))))
            prob_EA = p_A_t*(1 - tf.math.exp(-tf.einsum("p,p->p", rho_t, tf.ones(tf.shape(x[...,1])))))
        else:
            p_A  = tf.math.sigmoid(self.params['p_A'])
            prob_EI = (1 - p_A)*(1 - tf.math.exp(-tf.einsum("p,p->p", tf.math.exp(self.params['rho']), tf.ones(tf.shape(x[...,1])))))
            prob_EA = p_A*(1 - tf.math.exp(-tf.einsum("p,p->p", tf.math.exp(self.params['rho']), tf.ones(tf.shape(x[...,1])))))

        if self.params_guidance["delta"] is True:
            delta_t = self.choose_param(t, cpts, tf.math.exp(self.params['delta']), T)
            prob_AI = 1 - tf.math.exp(-tf.einsum("p,p->p", delta_t, tf.ones(tf.shape(x[...,1]))))
        else:
            prob_AI = 1 - tf.math.exp(-tf.einsum("p,p->p", tf.math.exp(self.params['delta']), tf.ones(tf.shape(x[...,1]))))
            
        if self.params_guidance["gamma_R"] is True:
            gamma_R_t = self.choose_param(t, cpts, tf.math.exp(self.params['gamma_R']), T)
            prob_IR = 1 - tf.math.exp(-tf.einsum("p,p->p", gamma_R_t, tf.ones(tf.shape(x[...,1]))))
        else:
            prob_IR = 1 - tf.math.exp(-tf.einsum("p,p->p", tf.math.exp(self.params['gamma_R']), tf.ones(tf.shape(x[...,1]))))
            
        if self.params_guidance["gamma_H"] is True:
            gamma_A_t = self.choose_param(t, cpts, tf.math.exp(self.params['gamma_H']), T)
            prob_AH = (1-prob_AI)*(1 - tf.math.exp(-tf.einsum("p,p->p", gamma_A_t, tf.ones(tf.shape(x[...,1])))))
        else:
            prob_AH = (1-prob_AI)*(1 - tf.math.exp(-tf.einsum("p,p->p", tf.math.exp(self.params['gamma_H']), tf.ones(tf.shape(x[...,1])))))

        p_SE = tf.expand_dims(prob_SE, axis = -1)
        p_EI = tf.expand_dims(prob_EI, axis = -1)
        p_EA = tf.expand_dims(prob_EA, axis = -1)
        p_AI = tf.expand_dims(prob_AI, axis = -1)
        p_IR = tf.expand_dims(prob_IR, axis = -1)
        p_AH = tf.expand_dims(prob_AH, axis = -1)
        zero = tf.zeros(tf.shape(p_SE))
        ones = tf.ones(tf.shape(p_SE))

        K_x_row_S = tf.concat(( 1 -  p_SE,            p_SE,     zero, zero,            zero, zero ), axis = -1)
        K_x_row_E = tf.concat((      zero, 1 - p_EI - p_EA,     p_EI, zero,            p_EA, zero ), axis = -1)
        K_x_row_I = tf.concat((      zero,            zero, 1 - p_IR, p_IR,            zero, zero ), axis = -1)
        K_x_row_R = tf.concat((      zero,            zero,     zero, ones,            zero, zero ), axis = -1)
        K_x_row_A = tf.concat((      zero,            zero,     p_AI, zero, 1 - p_AH - p_AI, p_AH ), axis = -1)
        K_x_row_H = tf.concat((      zero,            zero,     zero, zero,            zero, ones ), axis = -1)
        
        return tf.stack((K_x_row_S, K_x_row_E, K_x_row_I, K_x_row_R, K_x_row_A, K_x_row_H), axis = -2)
        
    
    def make_q_prevalence(self, t, T, cpts):

        def get_param(key):
            if self.params_guidance[key] is True:
                return tf.expand_dims(
                    self.choose_param(t, cpts, tf.math.sigmoid(self.params[key]), T),
                    axis=-1
                )
            else:
                return tf.expand_dims(tf.math.sigmoid(self.params[key]), axis=-1)

        q_S = get_param("q_S")
        q_E = get_param("q_E")
        q_I = get_param("q_I")
        q_R = get_param("q_R")
        q_A = get_param("q_A")
        q_H = get_param("q_H")

        return tf.concat((q_S, q_E, q_I, q_R, q_A, q_H), axis=-1)


    def make_q_incidence(self, t, T, cpts):

        # def get_param(key):
        #     if self.params_guidance[key] is True:
        #         return tf.expand_dims(tf.expand_dims(
        #             self.choose_param(t, cpts, tf.math.sigmoid(self.params[key]), T),
        #             axis=-1
        #         ), axis=-1)
        #     else:
        #         return tf.expand_dims(tf.expand_dims(tf.math.sigmoid(self.params[key]), axis=-1), axis=-1)

        # zero = tf.zeros((tf.shape(tf.math.sigmoid(self.params["q_SE"]))[0],1,1))
        # q_SE = get_param("q_SE")
        # q_EI = get_param("q_EI")
        # q_IR = get_param("q_IR")
    
        # Q_row_1 = tf.concat(( zero, q_SE, zero, zero), axis = -1)
        # Q_row_2 = tf.concat(( zero, zero, q_EI, zero), axis = -1)
        # Q_row_3 = tf.concat(( zero, zero, zero, q_IR), axis = -1)
        # Q_row_4 = tf.concat(( zero, zero, zero, zero), axis = -1)
        
        # return tf.concat((Q_row_1, Q_row_2, Q_row_3, Q_row_4), axis =-2)
        
        raise KeyError("Not yest available.")
    


class AsymptoticCompartmentalModel(ModelGeneric):

    '''

    '''

    def __init__(self, parameters_guidance, N, change_param_values, is_prevalence=True) -> None:
        super().__init__(parameters_guidance, N, change_param_values)

        self.is_prevalence = is_prevalence
        if is_prevalence:
            # assigning the step and observe functions to the prevalence model
            self.step_0 = self.step_0_prevalence
            self.step_t = self.step_t_prevalence
            self.observe_t = self.observe_t_prevalence
            
        else:
            # assigning the step and observe functions to the incidence model
            self.step_0 = self.step_0_incidence
            self.step_t = self.step_t_incidence
            self.observe_t = self.observe_t_incidence


    # initial step of the SIR model
    def step_0_prevalence(self):
        
        return self.make_p_0()
            
    def step_t_prevalence(self, x_tm1, t, T, cpts):
        
        K_tm1 = self.make_K(x_tm1, t, T, cpts)

        # compute the matrix vector product between K_tm1 and x_tm1 without sampling
        # K_tm1 has shape (..., n_from, n_to), x_tm1 has shape (..., n_from)
        # expected counts moving from i->j = x_tm1[..., i] * K_tm1[..., i, j]
        Z_tm1_t = tf.einsum('...ij,...i->...ij', K_tm1, x_tm1)

        return tf.reduce_sum(Z_tm1_t, axis = -2)

    def observe_t_prevalence(self, x_t, t, T, cpts):

        # emission_distribution = tfp.distributions.Binomial(x_t, probs = self.make_q_prevalence(t, T, cpts))
        q = self.make_q_prevalence(t, T, cpts)
        emission_distribution = tf.multiply(x_t, q)

        return emission_distribution    
    
    # initial step of the SIR model
    def step_0_incidence(self):

        # add a warning that this is not exact and needs to be implemented still

        
        #X_0 = tfp.distributions.Multinomial(total_count = self.N, probs = self.make_p_0())
    
        return tf.linalg.diag(X_0.sample())
    
    
    def step_t_incidence(self, Z_tm2_tm1, t, T, cpts):
        
        # x is the expected state
        x_tm1 = tf.reduce_sum(Z_tm2_tm1, axis = -2)

        K_tm1 = self.make_K(x_tm1, t, T, cpts)

        multinomial_kernel = tfp.distributions.Multinomial(x_tm1, probs = K_tm1)

        Z_tm1_t = multinomial_kernel.sample()

        return Z_tm1_t


    def observe_t_incidence(self, Z_tm1_t, t, T, cpts):

        emission_distribution = tfp.distributions.Binomial(Z_tm1_t, probs = self.make_q_incidence(t, T, cpts))

        return emission_distribution.sample()


# inherited model childer (SIR)
class AsymptoticSIR(AsymptoticCompartmentalModel):

    '''
    SIR parameters keys and parameters type, 
    for the initial distribution:
	"p_0R"  : initial probability of being removed, numeric in [0, 1]
	"p_0I"  : initial probability of being infected given being either susceptible or infected, numeric in [0, 1]
    for emission distribution, if prevalence:
	"q_S"   : probability of observing susceptible, numeric in [0, 1]
	"q_I"   : probability of observing infected, numeric in [0, 1]
	"q_R"   : probability of observing removed, numeric in [0, 1]
    for emission distribution, if incidence:
	"q_SI"  : probability of observing new infected, numeric in [0, 1]
	"q_IR"  : probability of observing new removed, numeric in [0, 1]
    for the dynamics:
	"gamma" : recovery rate, tensor, positive numeric (length depending on no of changepoints + 1)
	"beta"  : transmission rate, tensor, positive numeric (length depending on no of changepoints + 1)

    TODO: write a function that checks all were fed in a way or another

    '''

    def __init__(self, parameters_guidance, N, change_param_values, is_prevalence = True, optimisation_parameters_inits = None) -> None:
        super().__init__(parameters_guidance, N, change_param_values, is_prevalence)
        
        # Default values for optimisation parameters
        if optimisation_parameters_inits is None:
            optimisation_parameters_inits = {
                "beta": 1.0/np.exp(1),
                "gamma": 1.0/np.exp(1),
                "q_S": 0.1,
                "q_I": 0.1,
                "q_R": 0.1,
                "q_SI": 0.1,
                "q_IR": 0.1,
                "p_0I": 1/100,
                "p_0R": 1/100
            }
        
        self.optimisation_parameters_inits = optimisation_parameters_inits
        
        self.__known_params_init()
        if change_param_values is not None:
            # here we are in the simulation case
            self.__sim_parameter_init()
        else:
            # here we are in the estimation case
            self.__init_unknown_parameters()

    def init_tuning_procedure(grid, parameter_guidance):
        param_to_optim = parameter_guidance.copy()

        if grid == "model_defaults":
            q_grid = ([x / 100 for x in range(0, 11)] + 
                        [x / 100 for x in range(12, 21, 2)] + 
                        [x / 100 for x in range(25, 61, 5)])
            grid = {}
            for key in parameter_guidance:
                if key in ["q_I", "q_S", "q_R", "q_SI", "q_IR"]:
                    grid[key] = q_grid

            estimating_q = False
            for key in grid:
                if isinstance(param_to_optim[key], bool):
                    estimating_q = True

            if not estimating_q:
                for key in parameter_guidance:
                    if key in ["p_0I", "p_0R"]:
                        grid[key] = q_grid



        # Update grid and parameter guidance as needed
        for key in parameter_guidance:
            if not isinstance(param_to_optim[key], bool):
                grid[key] = param_to_optim[key]

            # The ones that change need to be set to False
            if param_to_optim[key] == True:
                param_to_optim[key] = False

            if not param_to_optim[key] and key in grid.keys():
                if isinstance(grid[key], Iterable):
                    param_to_optim[key] = 0.0

        # Create a list of parameter names and a corresponding list of TensorFlow constants
        param_names = list(grid.keys())
        tensor_list = [tf.constant(grid[key], dtype=tf.float32) for key in param_names]

        # Use tf.meshgrid to generate a grid of combinations, with 'ij' indexing for proper ordering
        meshes = tf.meshgrid(*tensor_list, indexing="ij")

        # Flatten each mesh into a 1-D tensor and stack them so each row is a parameter combination
        flat_meshes = [tf.reshape(m, [-1]) for m in meshes]
        param_combinations_tensor = tf.stack(flat_meshes, axis=1)

        # Convert the parameter combinations using native TensorFlow functions
        # We'll create a new dictionary to store the transformed grid values
        new_grid = {}
        for i, key in enumerate(param_names):
            values = param_combinations_tensor[:, i]
            if key == "beta" or key == "gamma":
                new_grid[key] = tf.math.log(values)
            elif key in ["q_S", "q_I", "q_R", "q_SI", "q_IR"]:
                new_grid[key] = logit(values)
            elif key in ["p_0I", "p_0R"]:
                new_grid[key] = logit(values)
            else:
                raise KeyError("Some parameters are not allowed in SIR.")

        return new_grid, param_to_optim

    def __known_params_init(self):
        for key in self.known_par_keys:
            if key == "beta" or key == "gamma":
                # TODO: add a check that the parameter guidance is of length 1
                self.params[key] = tf.math.log(tf.convert_to_tensor([self.params_guidance[key]], dtype = tf.float32))
            elif key == "q_S" or key == "q_I"  or key == "q_R"  or key == "q_SI"  or key == "q_IR":
                self.params[key] = logit(tf.convert_to_tensor([self.params_guidance[key]], dtype = tf.float32))
            elif key == "p_0I" or key == "p_0R":
                # if np.sum(self.params_guidance[key]) != 1:
                #     raise KeyError("'p' vector needs to sum to 1")
                self.params[key] = logit(tf.convert_to_tensor([self.params_guidance[key]], dtype = tf.float32))
            else:
                raise KeyError("Some parameters are not allowed in SIR.")

    def __sim_parameter_init(self):
        # sampling the changing parameters
        for key in self.change_par_keys:
            if key == "beta" or key == "gamma":
                self.params[key] = tf.math.log(tf.convert_to_tensor([self.change_param_values[key]], dtype = tf.float32))
            elif key == "q_S" or key == "q_I"  or key == "q_R"  or key == "q_SI"  or key == "q_IR":
                self.params[key] = logit(tf.convert_to_tensor([self.change_param_values[key]], dtype = tf.float32))
            else:
                raise KeyError("Some parameters are not allowed in SIR.")

 
    def __init_unknown_parameters(self):
        # sampling the changing parameters
        for key in self.change_par_keys:
            if key == "beta" or key == "gamma":
                # sample is drawn from a normal since it's on an unconstrained (log) scale
                # 2 is for the pre-change and post-change param
                # self.params[key] = tfp.distributions.Normal(loc = 0.0, scale = 0.2).sample((1, 2)) # reduced the variability here from 1 to 0.2
                self.params[key] = tf.math.log(tf.convert_to_tensor([[self.optimisation_parameters_inits[key], self.optimisation_parameters_inits[key]]], dtype=tf.float32))

            elif key == "q_S" or key == "q_I"  or key == "q_R"  or key == "q_SI"  or key == "q_IR" or key == "p_0I" or key == "p_0R":
                self.params[key] = logit(tf.convert_to_tensor([[self.optimisation_parameters_inits[key], self.optimisation_parameters_inits[key]]], dtype = tf.float32))
                
            else:
                raise KeyError("Some parameters are not allowed in SIR.")
        
        # sampling the stationary parameters
        for key in self.statio_par_keys:
            if key == "beta" or key == "gamma":
                self.params[key] =  tf.math.log(tf.convert_to_tensor([self.optimisation_parameters_inits[key]], dtype = tf.float32))
                
            elif key == "q_S" or key == "q_I"  or key == "q_R"  or key == "q_SI"  or key == "q_IR" or key == "p_0I" or key == "p_0R":
                self.params[key] = logit(tf.convert_to_tensor([self.optimisation_parameters_inits[key]], dtype = tf.float32))
                
            else:
                raise KeyError("Some parameters are not allowed in SIR.")



    def import_parameters(self, parameters_initialization):

        for key in parameters_initialization.keys():
            if key == "beta" or key == "gamma":
                self.params[key] = tf.math.log(tf.convert_to_tensor([parameters_initialization[key]], dtype = tf.float32))
            elif key == "q_S" or key == "q_I" or key == "q_R":
                self.params[key] = logit(tf.convert_to_tensor([parameters_initialization[key]], dtype = tf.float32))
            elif key == "p_0I" or key == "p_0R":
                self.params[key] = logit(tf.convert_to_tensor([parameters_initialization[key]], dtype = tf.float32))
            
    def export_final_parameters(self):
        out_dict = {}
        for key, value in self.params.items():
            if key == "beta" or key == "gamma":
                out_dict[key] = tf.exp(value).numpy()
            else:
                out_dict[key] = tf.math.sigmoid(value).numpy()
        return(out_dict)

    def make_p_0(self):

        p_0S = tf.expand_dims((1 - tf.math.sigmoid(self.params["p_0R"]))*(1 - tf.math.sigmoid(self.params["p_0I"])), axis = -1)
        p_0I = tf.expand_dims((1 - tf.math.sigmoid(self.params["p_0R"]))*tf.math.sigmoid(self.params["p_0I"]), axis = -1)
        p_0R = tf.expand_dims(tf.math.sigmoid(self.params["p_0R"]), axis = -1)
        
        return tf.concat((p_0S, p_0I, p_0R), axis = -1)

    def make_K(self, x, t, T, cpts):

        norm_N = tf.reduce_sum(x, axis = -1)

        if self.params_guidance["beta"] is True:
            beta_t = self.choose_param(t, cpts, tf.math.exp(self.params['beta']), T)
            prob_SI = 1 - tf.math.exp(-tf.einsum("p,p->p", beta_t, x[...,1]/norm_N))
        else:
            prob_SI = 1 - tf.math.exp(-tf.einsum("p,p->p", tf.math.exp(self.params['beta']), x[...,1]/norm_N))

        if self.params_guidance["gamma"] is True:
            gamma_t = self.choose_param(t, cpts, tf.math.exp(self.params['gamma']), T)
            prob_IR = 1 - tf.math.exp(-tf.einsum("p,p->p", gamma_t, tf.ones(tf.shape(x[...,1]))))
        else:
            prob_IR = 1 - tf.math.exp(-tf.einsum("p,p->p", tf.math.exp(self.params['gamma']), tf.ones(tf.shape(x[...,1]))))

        prob_SI = tf.expand_dims(prob_SI, axis = -1)
        prob_IR = tf.expand_dims(prob_IR, axis = -1)

        K_x_row_1 = tf.concat((             1 -  prob_SI  ,                   prob_SI  , tf.zeros(tf.shape(prob_SI)) ), axis = -1)
        K_x_row_2 = tf.concat((tf.zeros(tf.shape(prob_SI)),               1 - prob_IR  ,                   prob_IR   ), axis = -1)
        K_x_row_3 = tf.concat((tf.zeros(tf.shape(prob_SI)), tf.zeros(tf.shape(prob_SI)),  tf.ones(tf.shape(prob_SI)) ), axis = -1)

        return tf.stack((K_x_row_1, K_x_row_2, K_x_row_3), axis = -2)
    
    def make_q_prevalence(self, t, T, cpts):
        # If t, T, cpts are provided, allow for time-varying q_S, q_I, q_R
        def get_param(key):
            if self.params_guidance[key] is True:
                return tf.expand_dims(
                    self.choose_param(t, cpts, tf.math.sigmoid(self.params[key]), T),
                    axis=-1
                )
            else:
                return tf.expand_dims(tf.math.sigmoid(self.params[key]), axis=-1)

        q_S = get_param("q_S")
        q_I = get_param("q_I")
        q_R = get_param("q_R")

        return tf.concat((q_S, q_I, q_R), axis=-1)
    
    def make_q_incidence(self, t, T, cpts):

        # If t, T, cpts are provided, allow for time-varying q_S, q_I, q_R
        def get_param(key):
            if self.params_guidance[key] is True:
                return tf.expand_dims(tf.expand_dims(
                    self.choose_param(t, cpts, tf.math.sigmoid(self.params[key]), T),
                    axis=-1
                ), axis=-1)
            else:
                return tf.expand_dims(tf.expand_dims(tf.math.sigmoid(self.params[key]), axis=-1), axis=-1)

        zero = tf.zeros((tf.shape(tf.math.sigmoid(self.params["q_SI"]))[0],1,1))
        q_SI = get_param("q_SI")
        q_IR = get_param("q_IR")
    
        Q_row_1 = tf.concat(( zero, q_SI, zero), axis = -1)
        Q_row_2 = tf.concat(( zero, zero, q_IR), axis = -1)
        Q_row_3 = tf.concat(( zero, zero, zero), axis = -1)
        
        return tf.concat((Q_row_1, Q_row_2, Q_row_3), axis =-2)
    