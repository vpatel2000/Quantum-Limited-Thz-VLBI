import numpy as np
from matplotlib import pyplot as plt

bg_color = 'white'
line_color = 'black'
class ShadowPlotter:
    """
    Class for plotting and visualising shadows
    """

    def __init__(self, shadow, FFT_flag = False, is_line_plot=True):
        """
        Constructor for plotter.

        Parameters
        ----------
        shadow : ~einsteinpy.rays.Shadow
            The shadow object
        is_line_plot : bool, optional
            If the plot is a line plot or a contour plot. Defaults to True.
        """
        self.shadow = shadow
        self.is_intensity_plot = is_line_plot
        self.FFT_flag = FFT_flag

    def plot(self):
        """
        Plots the shadow.
        """ 
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        self.shadow.intensity = np.array(self.shadow.intensity)
        self.shadow.fb1 = np.array(self.shadow.fb1)
        self.shadow.fb2 = np.array(self.shadow.fb2)

        non_nan_flag = ~np.isnan(self.shadow.intensity)
        self.shadow.fb1 = self.shadow.fb1[non_nan_flag]
        self.shadow.fb2 = self.shadow.fb2[non_nan_flag]
        self.shadow.intensity = self.shadow.intensity[non_nan_flag]
        

        if self.is_intensity_plot:
            plt.plot(self.shadow.fb1, self.shadow.intensity, line_color)
            plt.plot(self.shadow.fb2, self.shadow.intensity, line_color)
            ax.set_xlabel("Impact Paramter (b)")
            ax.set_ylabel("Intensity (Emissivity)")
            ax.set_title("Intensity Plot")
        else:
            pass
            # theta1 = np.linspace(0, 2 * np.pi, len(self.shadow.fb1))
            # self.r1, self.theta1 = np.meshgrid(self.shadow.fb1, theta1)
            # self.values1, self.values2 = np.meshgrid(
            #     self.shadow.intensity, self.shadow.intensity
            # )
            # if ~self.FFT_flag:
            #     ax.set_xlabel(r"X ($R_s$ units)")
            #     ax.set_ylabel(r"Y ($R_s$ units)")
        return ax, fig

    def show(self):
        """
        Shows the plot.
        """
        if self.is_intensity_plot:
            plt.tight_layout()
            plt.show()
        else:
            # xx = self.r1 * np.cos(self.theta1)
            # yy = self.r1 * np.sin(self.theta1)
            # plt.figure(figsize=(7, 7))
            # plt.pcolormesh(xx, yy, self.values1, cmap=plt.cm.afmhot, shading="gouraud")
            # plt.title("Schwarzschild Black Hole")
            # plt.gca().set_aspect("equal", adjustable="box")
            plt.tight_layout()
            plt.show()

            
