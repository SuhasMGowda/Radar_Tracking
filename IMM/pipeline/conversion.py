import numpy as np


def spherical_to_cartesian(r, az, el):

    x = r * np.cos(el) * np.cos(az)
    y = r * np.cos(el) * np.sin(az)
    z = r * np.sin(el)
    return x, y, z


def cartesian_to_spherical(x, y, z):

    r = np.sqrt(x**2 + y**2 + z**2)
    r_safe = np.where(r == 0, 1e-6, r)

    az = np.arctan2(y, x)
    el = np.arcsin(np.clip(z / r_safe, -1.0, 1.0))

    return r, az, el