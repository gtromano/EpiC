import numpy as np
from math import *
def get_argmin(x = np.linspace(1e-3, 5, 1000), coef = [1,1]):
    miny = coef[0]*x[0] - coef[1]*log(x[0])
    print(miny)
    for i in x:
        y = coef[0]*i - coef[1]*log(i)
        if (miny > y):
            miny = y
            minx = i
    return minx

x = np.linspace(5, .01, 1000)
print(round(get_argmin(x, [1, 10]), 8))
