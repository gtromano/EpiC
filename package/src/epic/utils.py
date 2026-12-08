import numpy as np
import tensorflow as tf


def logit(p):
    return tf.math.log(p/(1-p))


def plot_epidemic(y_data, change=None, title="", x_label="X", y_label="Y"):
    """
    This function creates a line plot using plotnine with optional vertical lines.

    Args:
        y_data (list/numpy.array): The data for the y-axis.
        change (numpy.array, optional): A numpy array of integers for vertical line positions. Defaults to None.
        title (str, optional): The title of the plot. Defaults to "".
        x_label (str, optional): The label for the x-axis. Defaults to "X".
        y_label (str, optional): The label for the y-axis. Defaults to "Y".

    Returns:
        ggplot: The plot object.
    """
    # imported here, so that plotting is not a dependency of the method
    import pandas as pd
    from plotnine import ggplot, aes, geom_line, labs, theme_bw, geom_vline

    # Create x data based on y data length
    x_data = np.arange(len(y_data))  # Creates an array from 0 to length-1
    # Create dataframe from data
    df = pd.DataFrame({x_label: x_data, y_label: y_data})
    
    # Add vertical lines if change is provided
    plot = ggplot(df) + aes(x=df.columns[0], y=df.columns[1]) + geom_line(color="red")
    if change is not None:
        plot = plot + geom_vline(xintercept=change, linetype="dashed", color="gray")
    
    return plot + labs(title=title, x=x_label, y=y_label) + theme_bw()
