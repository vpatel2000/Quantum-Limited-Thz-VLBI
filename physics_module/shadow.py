import numpy as np
from astropy import units as u
from scipy.integrate import fixed_quad, quad
from scipy.interpolate import interp1d
from scipy.optimize import newton
# from sympy import  solve, Symbol, sqrt
from sympy import symbols, solveset, I, S, sqrt, im, oo, nan
## Edit - 11th August: Changed fixed_quad to quad 

class Shadow:
    """
    Class for plotting the shadow of Schwarzschild Black Hole enshrouded by
    optically thin Bondi-Michel accretion as seen by a distant observer.
    """

    @u.quantity_input(mass=u.kg, fov=u.km)
    def __init__(self, r_out1, r_out2, mass=1*u.kg, b = 0.0001, rin = 2, em = 2,  D = 1000):
        self.mass = mass.to(u.kg)
        self.rin = rin
        self.r_out1 = r_out1
        self.r_out2 = r_out2
        self.em = em
        self.GTT = lambda r: 1 - (2 * self.mass.value / r)
        self.GRR = lambda r: (1 - (2 * self.mass.value / r))**(-1)

        # elif self.metric == 'JMN1':
        #     self.horizon = 0.001
        #     self.M0 = M0
        #     self.Rb = 2*self.mass.value/M0
            
        #     self.GTT = lambda r: np.where(r <= self.Rb, (1 - M0) * (r / self.Rb) ** (M0 / (1 - M0)), 1 - (2 * self.mass.value / r))
        #     self.GRR = lambda r: np.where(r <= self.Rb, 1 / (1 - M0), (1 - (2 * self.mass.value / r))**(-1))
        
        # self.limit = limit
        self.b = b
        self.D = D
        self.b_crit = 3 * np.sqrt(3) * self.mass
        # self.z = list()
        # self.bfin = list()

    def final_intensity(self):
        if self.b > self.b_crit.value:
            r_tp = symbols('r_tp')
            # expr = (r_tp / sqrt(self.GTT(r_tp))) - i
            expr = r_tp**2 - self.GTT(r_tp)*self.b**2
            # Solve in the complex domain
            all_roots = solveset(expr, r_tp)

            ## Check for imaginary roots and trigger error if found
            imaginary_roots = [root for root in all_roots if root.has(I)]
            if imaginary_roots:
                raise ValueError(f'Imaginary roots found: {imaginary_roots}')
            
            # Filter to purely real roots
            # real_roots_part = [root for root in all_roots if im(root) == 0 and root != oo and root != -oo
            #         and root!=nan]
            real_roots_part = [root.as_real_imag()[0] for root in all_roots if root.as_real_imag()[0] > 0 and root != oo and root != -oo
                        and root!=nan]
            
            # Sort descending
            real_roots_sorted = sorted(real_roots_part, reverse=True)
            self.root = real_roots_sorted[0]

            self.intensity = self._intensity()

        elif self.b == self.b_crit.value:
            self.intensity = self._intensity_from_PS()
        else:
            self.intensity = self._intensity_from_shadow()
        
        return self.intensity

        # # Sort descending
        # if np.array(real_roots_part).size > 1:
        #     real_roots_sorted = sorted(real_roots_part, reverse=True)
        #     root = real_roots_sorted[0]
        # else:
        #     root = real_roots_part[0]
        # Take the first one if needed

        # root = solve(expr, r_tp)  
        # root = newton(self._root_equation, 0.1, args=(i,), maxiter=200) # 0.1
        # if np.isreal(x):
        # self.bfin.append(b)
        # self.z.append([b, root])
                

        # print(f"The b-root pairs are: {self.z}")
        # self.z = np.array(self.z)
        
        
        # if self.b > self.b_crit:
        #     self.intensity = self.k0
        # else:
        #     self.intensity = self.k1

        # self.intensity = self.k1 + self.k0
        # Just to make the plot symmetric on -x axis
        # self.fb1 = list(self.b2) + list(self.bfin)
        # self.fb2 = np.asarray(list(-np.asarray(self.b2)) + list(-np.asarray(self.bfin)))


    # def _compute_B(self):
    #     """
    #     Returns an array of impact parameters
    #     """
    #     # return self.b_crit.value + (self.fov.value-self.b_crit.value)*np.linspace(0,1,self.n_rays)**3
    #     return np.linspace(self.b_crit.value, self.fov.value, self.n_rays)[1:]

    # def _root_equation(self, r_tp, i):
    #     """
    #     Returns the root of the equation for ``r_tp`` (turning points) for some impact parameter
    #     """
    #     # emath.sqrt is domain-agnostic and this is a complex equation
    #     # r_tp / np.emath.sqrt(1 - (2 * int(self.mass.value) / r_tp)) - i
    #     return (r_tp / np.emath.sqrt(self.GTT(r_tp))) - i

    def _T(self, r,r0,r1):
        '''
        The fuction is set to inactive state as it was directly modifying the emision profile
        Instead truncation is done in directly when intensity is calculated. 
        Its like cutting out a circular emission region beyond a certain impact parameter
        See the following function in visibility_routines:
        def T(b,b0,b1):
            t = 0.5 * ( 1 + np.cos(np.pi * ( (b-b0)/(b1-b0)  ) ) )
            t[b<b0] = 1
            t[b>b1] = 0
            return t
        '''
        # if r < r0:
        #     t = 1
        # elif r > r0 and r < r1:
        #     t = 0.5 * ( 1 + np.cos(np.pi * ( (r-r0)/(r1-r0)  ) ) )
        # else:
        #     t = 0
        if r > 0 and r0 > 0 and r1 > 0:
            t = 1 
        return t

    def _intensity_blue_sch(self, r, b):
        """
        Returns the integrand for the blue shifted intensity to be integrated.
        Reference : Cosimo Bambi, 10.1103/PhysRevD.87.107501
        """
        
        GTT = self.GTT(r)
        GRR = self.GRR(r)
        # if (1 - (b**2 * GTT / (r**2))) < 0 and np.abs(1 - (b**2 * GTT / (r**2))) < 1e-15:
        #     KRKText = 0
        # else:
        KRKText = ((GTT / GRR) * (1 - (b**2 * GTT / (r**2))) ) ** 0.5

        Gblue = (
            (1 / GTT) - KRKText * (GRR / GTT) * ((1 - GTT) / (GTT * GRR)) ** 0.5
        ) ** (-1)
        
        Iblue = -(Gblue**3) * (GTT / (r**self.em)) * (1 / KRKText) * self._T(r, self.r_out1, self.r_out2)
        return Iblue

    def _intensity_red_sch(self, r, b):
        
        """
        Returns the integrand for the red shifted intensity to be integrated.
        Reference : Cosimo Bambi, 10.1103/PhysRevD.87.107501
        """

        GTT = self.GTT(r)
        GRR = self.GRR(r)
        # if (1 - (b**2 * GTT / (r**2))) < 0 and np.abs(1 - (b**2 * GTT / (r**2))) < 1e-15:
        #     KRKText = 0
        # else:
        KRKText = ((GTT / GRR) * (1 - (b**2 * GTT / (r**2))) ) ** 0.5

        Gred = (
            (1 / GTT) + KRKText * (GRR / GTT) * ((1 - GTT) / (GTT * GRR)) ** 0.5
        ) ** (-1)
        
        Ired = (Gred**3) * (GTT / (r**self.em)) * (1 / KRKText) * self._T(r, self.r_out1, self.r_out2)
        return Ired

    def _intensity(self):
        """
        Returns an array of the integrated values using ~scipy.integrate.quadrature as the
        intensities for the blue shifted and red shifted rays above the critical impact paratmeter
        from the distance to the emitter
        """

        val1, _ = quad(
                self._intensity_blue_sch, self.D, max(self.root+1e-11,self.rin), args=(self.b,), points=[1,10,1e2,1e3,1e4,1e5,1e6], epsrel = 1e-12, epsabs = 1e-12, limit = 200
            )
        
        if np.isnan(val1):
            raise ValueError(f'Nan encountered in val1: b = {self.b}')
        
        val2, _ = quad(
                self._intensity_red_sch, max(self.root+1e-11,self.rin), self.D, args=(self.b,), points=[1,10,1e2,1e3,1e4,1e5,1e6], epsrel = 1e-12, epsabs = 1e-12, limit = 200
            )
        
        if np.isnan(val2):
            raise ValueError(f'Nan encountered in val2: b = {self.b}')
        
        # for i in np.arange(len(self.z)):
        #     b = self.z[i][0]
        #     # val1, _ = fixed_quad(
        #     #     self._intensity_blue_sch, self.fov.value, self.z[i][1], args=(b,), n = 50
        #     # )
        #     # val2, _ = fixed_quad(
        #     #     self._intensity_red_sch, self.z[i][1], self.fov.value, args=(b,), n = 50
        #     # )
        #     val1, _ = quad(
        #         self._intensity_blue_sch, self.fov.value, self.z[i][1], args=(b,), epsrel = 1e-12, epsabs = 1e-12, limit = 200
        #     )
        #     val2, _ = quad(
        #         self._intensity_red_sch, self.z[i][1], self.fov.value, args=(b,), epsrel = 1e-12, epsabs = 1e-12, limit = 200
        #     )
        #     intensity.append(val1 + val2)
        return val1 + val2

    
    def _intensity_from_PS(self):
        """
        Returns an array of the integrated values using ~scipy.integrate.quadrature as the
        intensities for the blue shifted and red shifted rays below the critical impact paratmeter
        from the event horizon to the distance given.
        """
        # self.b2 = np.linspace(self.limit, self.b_crit.value, self.n_rays)[0:-1]
        ## Aug 19: Finer sampling near shadow radius. Power law sampling. Power used = 0.5
        # self.b2 = self.limit + (self.b_crit.value-self.limit)*np.linspace(0, 1, self.n_rays)**0.5

        val3, _ = quad(
                self._intensity_red_sch, max(self.rin,3+1e-11), self.D, args=(self.b,), points=[1,10,1e2,1e3,1e4,1e5,1e6], limit = 200, epsrel = 1e-12, epsabs = 1e-12
            )  # Photon sphere radius is 3M. AT PS integral value shoots to infinity. Hence delta = 1e-11 is added
        
        return val3

    def _intensity_from_shadow(self):
        """
        Returns an array of the integrated values using ~scipy.integrate.quadrature as the
        intensities for the blue shifted and red shifted rays below the critical impact paratmeter
        from the event horizon to the distance given.
        """
        # self.b2 = np.linspace(self.limit, self.b_crit.value, self.n_rays)[0:-1]
        ## Aug 19: Finer sampling near shadow radius. Power law sampling. Power used = 0.5
        # self.b2 = self.limit + (self.b_crit.value-self.limit)*np.linspace(0, 1, self.n_rays)**0.5

        val4, _ = quad(
                self._intensity_red_sch, self.rin, self.D, args=(self.b,), points=[1,10,1e2,1e3,1e4,1e5,1e6], limit = 200, epsrel = 1e-12, epsabs = 1e-12
            )
        return val4

    # def smoothen(self, points=500):
    #     """
    #     Sets the interpolated values for the intensities for smoothening of the plot
    #     using ~scipy.interpolate.interp1d
    #     """
    #     b_new = np.linspace(np.min(self.fb1), np.max(self.fb1), points)
    #     interpolation = interp1d(self.fb1, self.intensity, kind="cubic")
    #     smoothened = interpolation(b_new)
    #     self.intensity = smoothened
    #     self.fb1 = b_new
    #     self.fb2 = -1 * b_new


    def smoothen(self, points=500):
        """
        Sets the interpolated values for the intensities for smoothening of the plot
        using ~scipy.interpolate.interp1d
        """
        mask = self.fb1 > self.b_crit.value
        b_new = np.linspace(np.min(self.fb1), np.max(self.fb1), points)
        interpolation = interp1d(self.fb1[mask], self.intensity[mask], kind="cubic")
        smoothened = interpolation(b_new)
        self.intensity = smoothened
        self.fb1 = b_new
        self.fb2 = -1 * b_new

## Archive of old functions:
# def _intensity_red_sch(self, r, b):
#         """
#         Returns the integrand for the red shifted intensity to be integrated.
#         Reference : Cosimo Bambi, 10.1103/PhysRevD.87.107501
#         """
    
#         GTT = self.GTT(r)
#         GRR = self.GRR(r)
#         print(GTT)
#         KRKText = ((GTT / GRR) * (1 - (b**2 * GTT / (r**2)))) ** 0.5
#         Gred = (
#             (1 / GTT) + KRKText * (GRR / GTT) * ((1 - GTT) / (GTT * GRR)) ** 0.5
#         ) ** (-1)
        
#         Ired = -(Gred**3) * (GTT / (r**2)) * (1 / KRKText)
#         return Ired