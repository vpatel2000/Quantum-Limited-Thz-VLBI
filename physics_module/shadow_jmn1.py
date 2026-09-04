import numpy as np
from astropy import units as u
from scipy.integrate import fixed_quad, quad
from scipy.interpolate import interp1d
from scipy.optimize import newton
from sympy import symbols, solveset, I, S, sqrt, im, oo, nan

## Edit - 11th August: Changed fixed_quad to quad 

class Shadow_JMN1:
    """
    Class for plotting the shadow of JMN1 Naked singularity surrounded by a
    thin accreting emission disk as seen by a distant observer.
    """

    @u.quantity_input(mass=u.kg, fov=u.km)
    def __init__(self, r_out1, r_out2, mass, b = 0.0001, rin = 0, em = 2, D = 1000, M0 = 0.7):
      
        self.mass = mass.to(u.kg)
    
        # self.horizon = 0.001
        self.rin = rin
        self.r_out1 = r_out1
        self.r_out2 = r_out2
        self.em = em
        self.M0 = M0
        self.Rb = 2*self.mass.value/M0
        
        self.GTT_ext = lambda r: 1 - (2 * self.mass.value / r)
        self.GRR_ext = lambda r: (1 - (2 * self.mass.value / r))**(-1)

        self.GTT_int = lambda r: (1 - M0) * (r / self.Rb) ** (M0 / (1 - M0))
        self.GRR_int = 1 / (1 - M0)


        # self.GTT = lambda r: np.where(r <= self.Rb, (1 - M0) * (r / self.Rb) ** (M0 / (1 - M0)), 1 - (2 * self.mass.value / r))
        # self.GRR = lambda r: np.where(r <= self.Rb, 1 / (1 - M0), (1 - (2 * self.mass.value / r))**(-1))
        
        self.b = b
        self.D = D
        self.b_crit = 3 * np.sqrt(3) * self.mass
        self.b_full_moon_critical = (self.Rb / np.sqrt(self.GTT_ext(self.Rb))) ## both spacetimes are matched at Rb so we can take either of GTT_ext or GTT_int

    def final_intensity(self):
        if self.M0 > 2/3:
            if self.b > self.b_crit.value:
                r_tp = symbols('r_tp')

                # expr = (r_tp / sqrt(self.GTT(r_tp))) - i
                expr = r_tp**2 - self.GTT_ext(r_tp)*self.b**2

                # Solve in the complex domain
                all_roots = solveset(expr, r_tp)

                ## Check for imaginary roots and trigger error if found
                imaginary_roots = [root for root in all_roots if root.has(I)]
                if imaginary_roots:
                    raise ValueError(f'Imaginary roots found: {imaginary_roots}')
                
                # Filter to purely real roots
                # real_roots = [root for root in all_roots if im(root) == 0 and root != oo and root != -oo
                #         and root!=nan]
                
                real_roots_part = [root.as_real_imag()[0] for root in all_roots if root.as_real_imag()[0] > 0 and root != oo and root != -oo
                            and root!=nan]
                
                # Sort descending
                real_roots_sorted = sorted(real_roots_part, reverse=True)
                self.root1 = real_roots_sorted[0]

                self.intensity = self._intensity_external()

            elif self.b == self.b_crit.value:
                self.intensity = self._intensity_from_PS()
            else:
                self.intensity = self._intensity_from_JMN1int()

        else:

            if self.b > self.b_full_moon_critical:
                r_tp = symbols('r_tp')

                # expr = (r_tp / sqrt(self.GTT(r_tp))) - i
                expr = r_tp**2 - self.GTT_ext(r_tp)*self.b**2

                # Solve in the complex domain
                all_roots = solveset(expr, r_tp)

                ## Check for imaginary roots and trigger error if found
                imaginary_roots = [root for root in all_roots if root.has(I)]
                if imaginary_roots:
                    raise ValueError(f'Imaginary roots found: {imaginary_roots}')
                # Filter to purely real roots
                # real_roots = [root for root in all_roots if im(root) == 0 and root != oo and root != -oo
                #         and root!=nan]
                
                real_roots_part = [root.as_real_imag()[0] for root in all_roots if root.as_real_imag()[0] > 0 and root != oo and root != -oo
                            and root!=nan]
                
                # Sort descending
                real_roots_sorted = sorted(real_roots_part, reverse=True)
                self.root1 = real_roots_sorted[0]

                self.intensity = self._intensity_external()
            else:
                k = ( (1-self.M0) / ( self.Rb**( (self.M0) / (1-self.M0) ) ) )**0.5
                self.root2 = (self.b*k)**( (2-2*self.M0) / (2-3*self.M0) ) 

                self.intensity = self._intensity_from_JMN1int()

        return self.intensity
    
    # def _T(self, r,r0,r1):
    #     if r < r0:
    #         t = 1
    #     elif r > r0 and r < r1:
    #         t = 0.5 * ( 1 + np.cos(np.pi * ( (r-r0)/(r1-r0)  ) ) )
    #     else:
    #         t = 0
        
    #     return t
    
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
            t =1
        return t

    def _intensity_blue_sch(self, r, b):
        """
        **This function is valid for Rb < r < inf**

        Returns the integrand for the blue shifted intensity to be integrated.
        Reference : Cosimo Bambi, 10.1103/PhysRevD.87.107501
        """
        
        GTT_ext = self.GTT_ext(r)
        GRR_ext = self.GRR_ext(r)
        KRKText = ((GTT_ext / GRR_ext) * (1 - (b**2 * GTT_ext / (r**2))) ) ** 0.5
        Gblue = (
            (1 / GTT_ext) - KRKText * (GRR_ext / GTT_ext) * ((1 - GTT_ext) / (GTT_ext * GRR_ext)) ** 0.5
        ) ** (-1)
        
        Iblue = -(Gblue**3) * (GTT_ext / (r**self.em)) * (1 / KRKText) * self._T(r, self.r_out1, self.r_out2)

        # if r < 6:
        #     Iblue = -(Gblue**3) * (GTT_ext / (r**self.em)) * (1 / KRKText)
        # else:
        #     Iblue = -(Gblue**3) * (GTT_ext / (r**10)) * (1 / KRKText) 

        return Iblue

    def _intensity_red_sch(self, r, b):
        
        """
        **This function is valid for Rb < r < inf**

        Returns the integrand for the red shifted intensity to be integrated.
        Reference : Cosimo Bambi, 10.1103/PhysRevD.87.107501
        """
    
        GTT_ext = self.GTT_ext(r)
        GRR_ext = self.GRR_ext(r)

        # print((1 - (b**2 * GTT_ext / (r**2))))
        KRKText = ((GTT_ext / GRR_ext) * (1 - (b**2 * GTT_ext / (r**2))) ) ** 0.5
        Gred = (
            (1 / GTT_ext) + KRKText * (GRR_ext / GTT_ext) * ((1 - GTT_ext) / (GTT_ext* GRR_ext)) ** 0.5
        ) ** (-1)
        
        Ired = (Gred**3) * (GTT_ext / (r**self.em)) * (1 / KRKText) * self._T(r, self.r_out1, self.r_out2)

        # if r < 6:
        #     Ired = (Gred**3) * (GTT_ext / (r**self.em)) * (1 / KRKText)
        # else:
        #     Ired = (Gred**3) * (GTT_ext / (r**10)) * (1 / KRKText)

        return Ired

    def _intensity_red_JMN1(self, r, b):
        
        """
        **This function is valid for 0 < r < Rb (matching radius)**

        Returns the integrand for the red shifted intensity to be integrated from within matching radius.
        Reference : Cosimo Bambi, 10.1103/PhysRevD.87.107501
        """
    
        GTT_int = self.GTT_int(r)
        GRR_int = self.GRR_int

        # print((1 - (b**2 * GTT_int / (r**2))))
        KRKText = ((GTT_int / GRR_int) * (1 - (b**2 * GTT_int / (r**2))) ) ** 0.5
        Gred = (
            (1 / GTT_int) + KRKText * (GRR_int / GTT_int) * ((1 - GTT_int) / (GTT_int* GRR_int)) ** 0.5
        ) ** (-1)
        
        Ired = (Gred**3) * (GTT_int / (r**self.em)) * (1 / KRKText)
        return Ired

    def _intensity_blue_JMN1(self, r, b):
        """
        **This function is valid for 0 < r < Rb (matching radius)**

        Returns the integrand for the blue shifted intensity to be integrated.
        Reference : Cosimo Bambi, 10.1103/PhysRevD.87.107501
        """
        
        GTT_int = self.GTT_int(r)
        GRR_int = self.GRR_int
        KRKText = ((GTT_int / GRR_int) * (1 - (b**2 * GTT_int / (r**2))) ) ** 0.5
        Gblue = (
            (1 / GTT_int) - KRKText * (GRR_int / GTT_int) * ((1 - GTT_int) / (GTT_int * GRR_int)) ** 0.5
        ) ** (-1)
        
        Iblue = -(Gblue**3) * (GTT_int / (r**self.em)) * (1 / KRKText)
        return Iblue
    
    def _intensity_external(self):
        """
        Returns an array of the integrated values using ~scipy.integrate.quadrature as the
        intensities for the blue shifted and red shifted rays above the critical impact paratmeter
        from the distance to the emitter
        """
        # k0 = []
        # for i in np.arange(len(self.z)):
        b = self.b
        # val1, _ = fixed_quad(
        #     self._intensity_blue_sch, self.fov.value, self.z[i][1], args=(b,), n = 25
        # )
        # val2, _ = fixed_quad(
        #     self._intensity_red_sch, self.z[i][1], self.fov.value, args=(b,), n = 25
        # )
        # k0.append(val1 + val2)
        if self.b > self.D:
            val1 = 0
            val2 = 0
        else:
            val1, _ = quad(
                self._intensity_blue_sch, self.D, max(self.root1+1e-11,self.rin), args=(b,), points=[1,10,1e2,1e3,1e4,1e5,1e6, 1e7, 1e8, 1e9, 1e10, 1e11], epsrel = 1e-12, epsabs = 1e-12, limit = 200
            )
            val2, _ = quad(
                self._intensity_red_sch, max(self.root1+1e-11,self.rin), self.D, args=(b,), points=[1,10,1e2,1e3,1e4,1e5,1e6, 1e7, 1e8, 1e9, 1e10, 1e11], epsrel = 1e-12, epsabs = 1e-12, limit = 200
            )
            # k0.append(val1 + val2)
        return val1 + val2

    def _intensity_from_JMN1int(self):
        """
        Returns an array of the integrated values using ~scipy.integrate.quadrature as the
        intensities for the blue shifted and red shifted rays below the critical impact paratmeter
        from the event horizon to the distance given.
        """
        # self.b2 = np.linspace(self.limit, self.b_crit.value, self.n_rays)
        ## Aug 19: Finer sampling near shadow radius. Power law sampling. Power used = 0.5
        
        # k1 = list()
        if self.M0 > 2/3:
            # for i in self.bfin2:
            arg = self.b
            if self.rin <= self.Rb:
                val3, _ = quad(
                    self._intensity_red_JMN1, self.rin, self.Rb, args=(arg,), points=[1,10,1e2,1e3,1e4,1e5,1e6, 1e7, 1e8, 1e9, 1e10, 1e11], limit = 200, epsrel = 1e-12, epsabs = 1e-12
                )
                val4, _ = quad(
                    self._intensity_red_sch, self.Rb, self.D, args=(arg,), points=[1,10,1e2,1e3,1e4,1e5,1e6, 1e7, 1e8, 1e9, 1e10, 1e11], limit = 200, epsrel = 1e-12, epsabs = 1e-12
                )
            else:
                val3 = 0
                val4, _ = quad(
                    self._intensity_red_sch, self.rin, self.D, args=(arg,), points=[1,10,1e2,1e3,1e4,1e5,1e6, 1e7, 1e8, 1e9, 1e10, 1e11], limit = 200, epsrel = 1e-12, epsabs = 1e-12
                ) 
            # k1.append(val3+val4)
            return val3+val4
        
        else:
                # for i in np.arange(len(self.z2)):
            b = self.b

            if self.rin <= self.Rb:
            
                val3r, _ = quad(
                    self._intensity_red_JMN1, max(self.root2+1e-11, self.rin), self.Rb, args=(b,), points=[1,10,1e2,1e3,1e4,1e5,1e6, 1e7, 1e8, 1e9, 1e10, 1e11], limit = 200, epsrel = 1e-12, epsabs = 1e-12
                )

                val3b,_ = quad(
                    self._intensity_blue_JMN1, self.Rb, max(self.root2+1e-11, self.rin), args=(b,), points=[1,10,1e2,1e3,1e4,1e5,1e6, 1e7, 1e8, 1e9, 1e10, 1e11], limit = 200, epsrel = 1e-12, epsabs = 1e-12
                )

                val4r, _ = quad(
                    self._intensity_red_sch, self.Rb, self.D, args=(b,), points=[1,10,1e2,1e3,1e4,1e5,1e6, 1e7, 1e8, 1e9, 1e10, 1e11], limit = 200, epsrel = 1e-12, epsabs = 1e-12
                )

                val4b, _ = quad(
                    self._intensity_blue_sch, self.D, self.Rb , args=(b,), points=[1,10,1e2,1e3,1e4,1e5,1e6, 1e7, 1e8, 1e9, 1e10, 1e11], limit = 200, epsrel = 1e-12, epsabs = 1e-12
                )
            
            else:

                val3r = 0

                val3b = 0

                val4r, _ = quad(
                    self._intensity_red_sch, self.rin, self.D, args=(b,), points=[1,10,1e2,1e3,1e4,1e5,1e6, 1e7, 1e8, 1e9, 1e10, 1e11], limit = 200, epsrel = 1e-12, epsabs = 1e-12
                )

                val4b, _ = quad(
                    self._intensity_blue_sch, self.D, self.rin , args=(b,), points=[1,10,1e2,1e3,1e4,1e5,1e6, 1e7, 1e8, 1e9, 1e10, 1e11], limit = 200, epsrel = 1e-12, epsabs = 1e-12
                )
            # k1.append(val3r+val3b+val4r+val4b)
            return val3r+val3b+val4r+val4b

    def _intensity_from_PS(self):
        """
        Returns an array of the integrated values using ~scipy.integrate.quadrature as the
        intensities for the blue shifted and red shifted rays below the critical impact paratmeter
        from the event horizon to the distance given.
        """
        # self.b2 = np.linspace(self.limit, self.b_crit.value, self.n_rays)[0:-1]
        ## Aug 19: Finer sampling near shadow radius. Power law sampling. Power used = 0.5
        # self.b2 = self.limit + (self.b_crit.value-self.limit)*np.linspace(0, 1, self.n_rays)**0.5
        if self.M0 > 2/3:
        
            val_ps, _ = quad(
                    self._intensity_red_sch, max(self.rin,3+1e-11), self.D, args=(self.b,), points=[1,10,1e2,1e3,1e4,1e5,1e6, 1e7, 1e8, 1e9, 1e10, 1e11], limit = 200, epsrel = 1e-12, epsabs = 1e-12
                )  # Photon sphere radius is 3M. AT PS integral value shoots to infinity. Hence delta = 1e-11 is added
        
            return val_ps
    
    def smoothen(self, points=500):
        """
        Sets the interpolated values for the intensities for smoothening of the plot
        using ~scipy.interpolate.interp1d
        """
        b_new = np.linspace(np.min(self.fb1), np.max(self.fb1), points)
        interpolation = interp1d(self.fb1, self.intensity, kind="cubic")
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