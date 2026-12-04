__author__ = "ahuang314"

import jax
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

    def model(self):
        """Defines the Numpyro model, including the prior distribution of all arguments
        and a custom likelihood function.
        
        """
        args = numpyro.sample("args", self.dist)
        logL = self.logL(args)
        numpyro.factor("logL", logL)

    def run(self, rng_seed, num_warmup, num_samples, total_num_batches, chains_per_batch):
        """Runs the NUTS sampler.
        
        :param rng_seed: integer rng seed
        :param num_warmup: int, number of warmup iterations per chain
        :param num_samples: int, number of post-warmup iterations per chain
        :param total_num_batches: int, total number of batches of chains to run
        :param chains_per_batch: int, number of chains to run per batch. If computation is done on CPU,
            each batch is parallelized over CPU cores, and the batch size should be equal to the number of
            CPU cores you wish to use. If computation is done on single GPU, the batch is size is arbitrary
            and should be adjusted for optimal GPU use.
        :return: List of samples for each batch
        """

        if jax.default_backend() == "gpu":
            chain_method = "vectorized"
        elif jax.default_backend() == "cpu":
            chain_method = "parallel"
            if len(jax.devices(backend="cpu")) < chains_per_batch:
                print("Number of cpu devices is less than the chain batch size. Automatically adjusting chain batch size to match the number of devices.")
                chains_per_batch = len(jax.devices(backend="cpu"))

        if chains_per_batch == 1:
            chain_method = "sequential"

        samples = []
        key = jax.random.key(rng_seed)

        for _ in range(total_num_batches):
            key, subkey = jax.random.split(key)
            mcmc = MCMC(NUTS(self.model), num_warmup=num_warmup, num_samples=num_samples, num_chains=chains_per_batch, chain_method=chain_method)
            mcmc.run(subkey)
            samples.append(mcmc.get_samples(group_by_chain=True))

        return samples