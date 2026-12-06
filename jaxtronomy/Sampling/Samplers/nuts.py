__author__ = "ahuang314"

import jax
from jax import numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

class NUTS_Sampler:
    """Posterior sampling using Numpyro's NUTS sampler."""

    def __init__(
        self,
        logL_func,
        args_mean,
        args_sigma,
        args_lower,
        args_upper,
    ):
        """
        :param logL_func: callable function, usually the logL function from the likelihood module
        :param args_mean: array of args, to be used as the mean of a normal distribution
            obtained by using Param.kwargs2args
        :param args_sigma: array of args, to be used as the std of a normal distribution
            obtained by using Param.kwargs2args
        :param args_lower: array of args, to be used as the lower bound of a normal distribution
            obtained by using Param.kwargs2args
        :param args_upper: array of args, to be used as the upper bound of a normal distribution
            obtained by using Param.kwargs2args
        """
        self.logL = logL_func
        self.dist = dist.TruncatedNormal(
            args_mean, args_sigma, low=args_lower, high=args_upper
        )
        self.num_param = len(args_mean)

    def model(self):
        """Defines the Numpyro model, including the prior distribution of all arguments
        and a custom likelihood function.
        
        """
        args = numpyro.sample("args", self.dist)
        logL = self.logL(args)
        numpyro.factor("_logL", logL)
        numpyro.deterministic("logL", logL)

    def run(self, rng_seed, num_warmup, samples_per_chain, chains_per_batch, num_batches):
        """Runs the NUTS sampler.
        
        :param rng_seed: integer rng seed
        :param num_warmup: int, number of warmup iterations per chain
        :param samples_per_chain: int, number of post-warmup iterations per chain
        :param chains_per_batch: int, number of chains to run per batch.
            On CPU: one chain per CPU core, chains_per_batch = number of cores you want to use.
            On single GPU: equals the number of chains that are vectorized.
        :param num_batches: int, total number of batches of chains to run, so that the total number of chains is
            chains_per_batch * num_batches.
        :return: tuple(samples, logL).
            -samples: flattened array of all samples, with shape [total_samples, num_param] where the total
                number of samples is num_samples * num_batches * chains_per_batch. Warmup samples are not included.
            -logL: the corresponding logL for all samples
        """

        if jax.default_backend() == "gpu":
            chain_method = "vectorized"
        elif jax.default_backend() == "cpu":
            chain_method = "parallel"
            num_devices = len(jax.devices(backend="cpu"))
            if num_devices < chains_per_batch:
                print(f"Number of cpu devices {num_devices} is less than the desired chains per batch {chains_per_batch}. Automatically adjusting chain batch size to match the number of devices.")
                chains_per_batch = num_devices

        if chains_per_batch == 1:
            chain_method = "sequential"

        total_num_samples = samples_per_chain * num_batches * chains_per_batch
        samples = jnp.zeros((total_num_samples, self.num_param))
        logL = jnp.zeros(total_num_samples)

        key = jax.random.key(rng_seed)

        for i in range(num_batches):
            key, subkey = jax.random.split(key)
            mcmc = MCMC(NUTS(self.model), num_warmup=num_warmup, num_samples=samples_per_chain, num_chains=chains_per_batch, chain_method=chain_method)
            mcmc.run(subkey)

            output = mcmc.get_samples(group_by_chain=False)
            i1 = i * samples_per_chain * chains_per_batch
            i2 = (i + 1) * samples_per_chain * chains_per_batch
            samples = samples.at[i1:i2].set(output["args"])
            logL = logL.at[i1:i2].set(output["logL"])

        print(mcmc.last_state)
        return samples, logL