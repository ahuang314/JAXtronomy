"""Routines that manipulate convolution kernels."""

from jax import jit, lax, numpy as jnp


@jit
def estimate_amp(data, x_pos, y_pos, psf_kernel):
    """Estimates the amplitude of a point source located at x_pos, y_pos.

    :param data:
    :param x_pos:
    :param y_pos:
    :param psf_kernel:
    :return:
    """
    num_pix_y, num_pix_x = jnp.shape(data)
    x_int = (jnp.round(x_pos - 0.49999)).astype(int)
    y_int = (jnp.round(y_pos - 0.49999)).astype(int)
    # TODO: make amplitude estimate not susceptible to rounding effects on which pixels to chose to estimate the amplitude
    conditions = True
    conditions = jnp.where(x_int <= 2, False, conditions)
    conditions = jnp.where(x_int >= num_pix_x - 2, False, conditions)
    conditions = jnp.where(y_int <= 2, False, conditions)
    conditions = jnp.where(y_int >= num_pix_y - 2, False, conditions)

    sum = jnp.sum(lax.dynamic_slice(data, start_indices=(y_int - 2, x_int - 2), slice_sizes=(5, 5)))
    mean_image = jnp.maximum(sum, 0)

    num = len(psf_kernel)
    center = int((num - 0.5) / 2)
    mean_kernel = jnp.sum(psf_kernel[center - 2 : center + 3, center - 2 : center + 3])
    amp_estimated = jnp.where(conditions, mean_image / mean_kernel, 0)

    return amp_estimated
