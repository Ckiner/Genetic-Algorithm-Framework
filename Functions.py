import numpy as np

def RastriginFunction(x):
    A = 10
    n = len(x)

    return A*n + np.sum(
        np.power(x, 2) - (A * np.cos(2*np.pi*x))
    )

def SphereFunction(x):
    return np.sum(np.power(x, 2))

def RosenbrockFunction(x):
    return np.sum(
        100 * ((x[1:] - x[:-1]**2)**2) + (x[:-1] - 1)**2
    )