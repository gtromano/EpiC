import tensorflow as tf


class PAL():
    def __init__(self, is_prevalence=True, optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=0.05), n_grad_steps = 3000, checkpoint = 50, verbose = False) -> None:
        self.optimizer = optimizer
        self.n_grad_steps = n_grad_steps
        self.checkpoint = checkpoint
        self.verbose = verbose
        self.is_prevalence = is_prevalence
        if is_prevalence:
            self.evaluate = self.evaluate_prevalence
        else:
            self.evaluate = self.evaluate_incidence
    
    # TODO: enforce that model is typed as Model
    def evaluate_prevalence(self, model, y, cpts):

        T = tf.shape(y)[0]
        
        if not model.is_prevalence:
            raise TypeError("The model is an incidence model. Please call PAL with argument is_prevalence=False")

        lambda_0 = model.N * model.make_p_0()
        initial_likelihood = tf.zeros(tf.shape(lambda_0)[:-1])

        def body(input, t):

            lambda_tm1, _ = input

            K_lambda_tm1 = model.make_K(lambda_tm1, t, T, cpts)
            lambda_t_tm1 = self.__poisson_prediction_prevalence(lambda_tm1, K_lambda_tm1)

            lambda_t, log_likelihood_increment = self.__poisson_update_prevalence(lambda_t_tm1, model.make_q_prevalence(t, T, cpts), y[t,...])

            return lambda_t, log_likelihood_increment

        _, LogLike = tf.scan(body, tf.range(0, T), initializer = (lambda_0, initial_likelihood))

        return tf.reduce_sum(LogLike, axis =0)
    
    # TODO we want to add in-sample and out-of-sample prediction, these can be a modified version of evalute 
    # where u run the same thing up to T and then you just do blind _prediction
    
    @staticmethod
    def _poisson_deviance(y, mu):
        # log Pois(y | mu) = y log(mu/y) + y - mu  +  [y log y - y - lgamma(y+1)].
        # The bracket depends on the data only, so it cancels in every comparison of fits on the
        # same y (GLR, candidate and checkpoint selection, pre-tuning) and is dropped. What is
        # left is O(1) when mu is close to y, so float32 keeps its precision for large counts,
        # whereas the three terms of the full log-pmf are each of size y log y and nearly cancel.
        # Written as y log1p((mu - y)/y) - (mu - y). For y = 0 it gives -mu (and 0 when mu = 0 as
        # well); y is replaced by 1 in the division there, so that the gradient stays finite.
        # log1p returns -inf once mu - y rounds to -y (mu below about 6e-8 y in float32); there
        # log(mu) - log(y) is used, which is finite for mu > 0. The inner tf.where keep the
        # unused branch finite, so that its gradient is not NaN.
        delta = mu - y
        y_pos = tf.where(y > 0, y, tf.ones_like(y))
        ratio = delta/y_pos
        near = ratio > -1
        log_near = tf.math.log1p(tf.where(near, ratio, tf.zeros_like(ratio)))
        log_far = tf.math.log(tf.where(near, y_pos, mu)) - tf.math.log(y_pos)
        return y*tf.where(near, log_near, log_far) - delta

    def __poisson_prediction_prevalence(self, lambda_tm1, K_lambda_tm1):
        return tf.einsum("pi,pij->pj", lambda_tm1, K_lambda_tm1)
    
    def __poisson_update_prevalence(self, lambda_t_tm1, q, y_t):
        
        lambda_t = y_t + (1 - q)*lambda_t_tm1

        mu_t = q*lambda_t_tm1

        poisson_loglikelihood = self._poisson_deviance(y_t, mu_t)

        loglikelihood_increment = tf.reduce_sum(poisson_loglikelihood, axis = -1)

        return lambda_t, loglikelihood_increment
    
    # TODO: enforce that model is typed as Model
    def evaluate_incidence(self, model, y, cpts):

        T = tf.shape(y)[0]

        if model.is_prevalence:
            raise TypeError("The model is a prevalence model. Please call PAL with argument is_prevalence=True.")

        Lambda_0 = tf.linalg.diag(model.N * model.make_p_0())
        initial_likelihood = tf.zeros(tf.shape(Lambda_0)[:-2])

        def body(input, t):

            Lambda_tm1, _ = input

            lambda_tm1 = tf.reduce_sum(Lambda_tm1, axis = -2)
            K_lambda_tm1 = model.make_K(lambda_tm1, t, T, cpts)
            Lambda_t_tm1 = self.__poisson_prediction_incidence(Lambda_tm1, K_lambda_tm1)

            Lambda_t, log_likelihood_increment = self.__poisson_update_incidence(Lambda_t_tm1, model.make_q_incidence(t, T, cpts), y[t,...])

            return Lambda_t, log_likelihood_increment

        _, LogLike = tf.scan(body, tf.range(0, T), initializer = (Lambda_0, initial_likelihood))

        return tf.reduce_sum(LogLike, axis =0)
    
    # TODO we want to add in-sample and out-of-sample prediction, these can be a modified version of evalute 
    # where u run the same thing up to T and then you just do blind _prediction
    
    def __poisson_prediction_incidence(self, Lambda_tm1, K_lambda_tm1):
        
        lambda_tm1 = tf.reduce_sum(Lambda_tm1, axis = -2)
        return tf.einsum("pi,pij->pij", lambda_tm1, K_lambda_tm1)
    
    def __poisson_update_incidence(self, Lambda_t_tm1, q, y_t):
        
        Lambda_t = y_t + (1 - q)*Lambda_t_tm1

        mu_t = q*Lambda_t_tm1

        poisson_loglikelihood = self._poisson_deviance(y_t, mu_t)

        loglikelihood_increment = tf.reduce_sum(poisson_loglikelihood, axis = [-2, -1])

        return Lambda_t, loglikelihood_increment
    
    # added reduce retracing here
    # params is the full dict of model parameters, passed explicitly and installed in the model
    # only while tracing. A trace that read model.params itself would keep the tensors of the
    # call that traced it, and a later call on the same model would differentiate stale values.
    @tf.function(jit_compile=True, reduce_retracing=True)
    def compute_gradient(self, model, y, cpts, params):

        keys_for_gradient = model.change_par_keys + model.statio_par_keys
        params_for_gradient = [params[key] for key in keys_for_gradient]

        stored_params = model.params
        model.params = dict(params)
        try:
            with tf.GradientTape() as g:
                g.watch(params_for_gradient)
                loss = -self.evaluate(model, y, cpts)#/normalizer #/tf.cast(model.N, dtype = tf.float32)
        finally:
            model.params = stored_params

        return loss, g.gradient(loss, params_for_gradient)

    def optimise_params(self, model, y, cpts, n_grad_steps=None):

        # n_grad_steps overrides self.n_grad_steps for this call only, so that a shared instance
        # keeps its own step count
        if n_grad_steps is None:
            n_grad_steps = self.n_grad_steps

        # init of a new optimizer
        optimizer = self.optimizer()

        keys_for_gradient = model.change_par_keys + model.statio_par_keys

        for key in keys_for_gradient:
            model.params[key] = tf.Variable(model.params[key])

        # current values of all parameters, as plain tensors (see compute_gradient)
        current_params = lambda: {key: tf.convert_to_tensor(value) for key, value in model.params.items()}

        loss, gradients = self.compute_gradient(model, y, cpts, current_params())
        loss_history = tf.expand_dims(loss, axis =0)

        
        parameters_table_history = {key:tf.expand_dims(tf.identity(model.params[key]), axis = 0) for key in keys_for_gradient} 

        iteration  = 0
        while (iteration<n_grad_steps):

            optimizer.apply_gradients(zip(gradients, [model.params[key] for key in keys_for_gradient]))
            
            loss, gradients = self.compute_gradient(model, y, cpts, current_params())
                    
            iteration = iteration + 1
            
            if iteration % self.checkpoint==0:

                if self.verbose:
                    print(iteration)
                
                params_dict_copy = {key:tf.expand_dims(tf.identity(model.params[key]), axis = 0) for key in keys_for_gradient}
                
                # first dimension history, second dimension splits and third left-right
                parameters_table_history = {key: tf.concat((parameters_table_history[key], params_dict_copy[key]), axis = 0) for key in keys_for_gradient}
                
                loss_history = tf.concat((loss_history, tf.expand_dims(loss, axis =0)), axis = 0)
        
        n_splits = tf.shape(loss_history)[-1]
        index_best_lost = tf.math.argmin(loss_history, axis =0)
        index_best_lost_nd = tf.stack((index_best_lost, tf.cast(tf.linspace(0, n_splits-1, n_splits), tf.int64)), axis = 1 )
        
        for key in keys_for_gradient:
         
            model.params[key] = tf.gather_nd(parameters_table_history[key], index_best_lost_nd) 

        return loss_history, parameters_table_history