import itertools as it

import matplotlib.pyplot as plt
import matplotlib.markers as mk
import numpy as np
import pandas as pd

import falkner_skan as fs


plt.rcdefaults()
plt.rc('lines', markersize=6)
plt.rc('markers', fillstyle='none')
plt.rc('axes', grid=True)
plt.rc('legend', framealpha=0.7)
plt.rc('savefig', dpi=200, bbox='tight')
plt.rc('figure.constrained_layout', use=True)
plt.close('all')


def get_markers_iterator():
    '''
    Returns an iterator that loops over all the filled markers.
    '''
    return it.cycle(mk.MarkerStyle.filled_markers)


class Integrator:
    '''
    Integrates the laminar boundary layer equations one step in the x direction.
    '''

    def __init__(self, u0, v0, dx, dy, nu, ue0, ue):
        self.u0 = u0
        self.v0 = v0
        self.dx = dx
        self.dy = dy
        self.nu = nu
        self.ue0 = ue0
        self.ue = ue
        self._assemble()
        self._solve()

    def _assemble(self):
        '''
        Assembles the system of equations.
        '''
        self.n = len(self.u0)
        self.a = np.zeros((self.n-2, self.n))
        self.b = np.zeros(self.n-2)
        for i in range(self.n-2):
            p = i+1
            alpha, beta = self._calculate_coefficients(p)
            self.a[i, p-1] = -alpha
            self.a[i, p] = 1+2*alpha
            self.a[i, p+1] = -alpha
            self.b[i] = self.u0[p]-beta*(self.u0[p+1]-self.u0[p-1])
            self.b[i] += (self.ue**2-self.ue0**2)/(2*self.u0[p])
        self.b -= np.dot(self.a[:, [0, -1]], [0, self.ue])
        self.a = self.a[:, 1:-1]

    def _calculate_coefficients(self, i):
        '''
        Calculates the coefficients for the given point.
        '''
        alpha = self.nu*self.dx/(self.u0[i]*self.dy**2)
        beta = self.v0[i]*self.dx/(2*self.u0[i]*self.dy)
        return alpha, beta

    def _solve(self):
        '''
        Solves the system of equations.
        '''
        self._solve_u()
        self._solve_v()

    def _solve_u(self):
        '''
        Calculates the x axis velocity in the next step.
        '''
        self.u = np.zeros(self.n)
        self.u[-1] = self.ue
        self.u[1:-1] = np.linalg.solve(self.a, self.b)

    def _solve_v(self):
        '''
        Calculates the y axis velocity in the next step.
        '''
        self.v = np.zeros(self.n)
        for i in range(1, self.n):
            du = 0.5*(self.u[i]-self.u0[i]+self.u[i-1]-self.u0[i-1])
            self.v[i] = self.v[i-1]-self.dy/self.dx*du


def blasius_profile(u_inf, nu, x, y):
    '''
    Calculates the velocity profile from the solution to the Blasius equation.
    '''
    df = pd.read_csv('blasius.csv')
    eta = y*np.sqrt(u_inf/(2*nu*x))
    f1 = np.interp(eta, df['eta'], df['f1'])
    f = np.interp(eta, df['eta'], df['f'])
    u = u_inf*f1
    v = np.sqrt(nu*u_inf/(2*x))*(eta*f1-f)
    return u, v


class Solver:
    '''
    Solves the laminar boundary equations along the given x coordinates.
    '''

    def __init__(self, x, h, ny, nu, ue):
        self.x = x
        self.h = h
        self.ny = ny
        self.nu = nu
        self.ue = ue
        self._set_y()
        self._set_initial_conditions()
        self._set_post_process_variables()
        self._solve()
        self._calculate_y_plus()

    def _set_y(self):
        '''
        Sets the y coordinates.
        '''
        self.y = np.linspace(0, self.h, self.ny)
        self.dy = np.diff(self.y)[0]

    def _set_initial_conditions(self):
        '''
        Calculates the velocity profile for the given conditions.
        '''
        self.u = np.zeros((len(self.x), self.ny))
        self.v = np.zeros((len(self.x), self.ny))
        m = np.log(self.ue[1]/self.ue[0])/np.log(self.x[1]/self.x[0])
        beta = (2*m)/(m+1)
        u, y, v = fs.calculate_profile(self.ue[0], self.nu, self.x[0], beta)
        self.u[0] = np.interp(self.y, y, u)
        self.v[0] = np.interp(self.y, y, v)

    def _set_post_process_variables(self):
        '''
        Initialises the post-process variables.
        '''
        self.du_dy = np.zeros(len(self.x))
        self.delta_99 = np.zeros(len(self.x))
        self.disp_th = np.zeros(len(self.x))
        self.mom_th = np.zeros(len(self.x))
        self.re_theta = np.zeros(len(self.x))
        self.shape_factor = np.zeros(len(self.x))

    def _solve(self):
        '''
        Solves the laminar boundary layer equations.
        '''
        print('\nIntegrating the laminar boundary layer equations')
        dx = np.diff(self.x)
        self.i = 0
        self._post_process()
        while self.i < len(self.x)-1 and self.du_dy[self.i] > 0:
            integrator = Integrator(self.u[self.i], self.v[self.i], dx[self.i],
                self.dy, self.nu, self.ue[self.i], self.ue[self.i+1])
            self.u[self.i+1] = integrator.u
            self.v[self.i+1] = integrator.v
            self.i += 1
            self._post_process()
        if self.du_dy[self.i] < 0:
            print(('Stopped the simulation because the velocity gradient at the'
                ' wall became negative'))

    def _post_process(self):
        '''
        Post-processes the solution at the current step.
        '''
        self.du_dy[self.i] = self.u[self.i, 1]/self.dy
        self.delta_99[self.i] = np.interp(0.99*self.ue[self.i], self.u[self.i],
            self.y)
        ddelta_star_dy = 1-self.u[self.i]/self.ue[self.i]
        self.disp_th[self.i] = np.trapezoid(ddelta_star_dy, self.y)
        dtheta_dy = self.u[self.i]/self.ue[self.i]
        dtheta_dy *= (1-self.u[self.i]/self.ue[self.i])
        self.mom_th[self.i] = np.trapezoid(dtheta_dy, self.y)
        self.re_theta[self.i] = self.ue[self.i]*self.mom_th[self.i]/self.nu
        self.shape_factor[self.i] = self.disp_th[self.i]/self.mom_th[self.i]
        print((f'  x = {self.x[self.i]*1e3:.6f} [mm], '
            f'du/dy = {self.du_dy[self.i]:.4e} [1/s], '
            f'delta_99 = {self.delta_99[self.i]*1e3:.2f} [mm], '
            f're_theta = {self.re_theta[self.i]:.2f} [-], '
            f'shape_factor = {self.shape_factor[self.i]:.2f} [-]'))

    def _calculate_y_plus(self):
        '''
        Calculates the y+.
        '''
        self.u_star = np.sqrt(self.nu*self.du_dy)
        self.cell_size = self.nu/self.u_star


def plot_profiles(profiles, title):
    '''
    Plots the given velocity profile.
    '''
    fig, ax = plt.subplots(figsize=(4, 9))
    for p in profiles:
        ax.plot(p['u'], p['y']*1e3, marker=p['m'], ls=p['ls'], label=p['label'])
    ax.legend()
    ax.set_xlabel('u [m/s]')
    ax.set_ylabel('y [mm]')
    ax.set_title(title)
    fig.show()


class FlatPlate:
    '''
    Solves the laminar boundary layer in a flat plate with no pressure gradient.
    '''

    def __init__(self, x_start, x_end, nx, u_inf, nu, ymax, ny):
        self.x = np.linspace(x_start, x_end, nx)
        self.u_inf = u_inf
        self.nu = nu
        self.ymax = ymax
        self.ny = ny
        self._solve()
        self._plot_profile()
        self._plot_cf()

    def _solve(self):
        '''
        Calculates the solution.
        '''
        ue = u_inf*np.ones(len(self.x))
        self.solver = Solver(self.x, self.ymax, self.ny, self.nu, ue)

    def _plot_profile(self):
        '''
        Plots the velocity profile.
        '''
        uc, vc = blasius_profile(self.u_inf, self.nu, self.x[-1], self.solver.y)
        error = max(abs(self.solver.u[-1, 1:]/uc[1:]-1))*1e2
        print(f'Maximum relative error in u: {error:.4f} [%]')
        profiles = [
            {'y': self.solver.y, 'u': uc,
                'label': 'Blasius solution', 'm': None, 'ls': '-'},
            {'y': self.solver.y, 'u': self.solver.u[-1],
                'label': 'Numerical solution', 'm': '.', 'ls': ''},
        ]
        plot_profiles(profiles, f'x = {self.x[-1]*1e3:.2f} [mm]')

    def _plot_cf(self):
        '''
        Plots the cf distribution along x.
        '''
        re_x = self.u_inf*self.x/self.nu
        cf_an = 0.664/np.sqrt(re_x)
        cf = 2/self.u_inf**2*self.nu*self.solver.du_dy
        error = max(abs(cf-cf_an)/cf_an)*1e2
        print(f'Maximum relative error in cf: {error:.4f} [%]')
        fig, ax = plt.subplots()
        ax.plot(self.x*1e3, cf_an, label='Blasius solution')
        ax.plot(self.x*1e3, cf, marker='.', ls='', label='Numerical solution')
        ax.legend()
        ax.set_xlabel('x [mm]')
        ax.set_ylabel(r'$c_f$ [-]')
        fig.show()


class FalknerSkan:
    '''
    Solves the Falkner-Skan equation.
    '''

    def __init__(self, x_start, x_end, nx, u0, beta, nu, ymax, ny):
        self.x = np.linspace(x_start, x_end, nx)
        self.u0 = u0
        self.beta = beta
        self.nu = nu
        self.ymax = ymax
        self.ny = ny
        self._solve()
        self._calculate_fs_solution()
        self._plot_profile()
        self._plot_cf()

    def _solve(self):
        '''
        Solves the laminar boundary layer equations.
        '''
        self.m = self.beta/(2-self.beta)
        self.k = self.u0/self.x[0]**self.m
        self.ue = self.k*self.x**self.m
        self.solver = Solver(self.x, self.ymax, self.ny, self.nu, self.ue)

    def _calculate_fs_solution(self):
        '''
        Calculates the solution to the Falkner-Skan equation.
        '''
        self.fs_solver = fs.get_solver(self.beta)
        self.uc, self.yc, self.vc = self.fs_solver.calculate_velocities(
            self.x[-1], self.ue[-1], self.nu)
        u_ref = np.interp(self.solver.y, self.yc, self.uc)
        error = max(abs(self.solver.u[-1, 1:]/u_ref[1:]-1))*1e2
        print(f'\nMaximum relative error in u: {error:.4f} [%]')

    def _plot_profile(self):
        '''
        Plots the velocity profile.
        '''
        profiles = [
            {'y': self.yc, 'u': self.uc,
                'label': 'Falkner-Skan solution', 'm': None, 'ls': '-'},
            {'y': self.solver.y, 'u': self.solver.u[-1],
                'label': 'Numerical solution', 'm': '.', 'ls': ''},
        ]
        title = ((f'Falkner-Skan flow\n'
            r'$\beta$'+f' = {self.beta:.2f} [-], '
            f'x = {self.x[-1]*1e3:.2f} [mm]'))
        plot_profiles(profiles, title)

    def _plot_cf(self):
        '''
        Plots the cf distribution along x.
        '''
        cf_an = self.fs_solver.f2[0]
        cf_an *= np.sqrt(2*(self.m+1)*self.nu*self.ue**3/(self.u0**4*self.x))
        cf = 2/self.u0**2*self.nu*self.solver.du_dy
        error = max(abs(cf-cf_an)/cf_an)*1e2
        print(f'Maximum relative error in cf: {error:.4f} [%]')
        fig, ax = plt.subplots()
        ax.plot(self.x*1e3, cf_an, label='Falkner-Skan solution')
        ax.plot(self.x*1e3, cf, marker='.', ls='', label='Numerical solution')
        ax.legend()
        ax.set_xlabel('x [mm]')
        ax.set_ylabel(r'$c_f$ [-]')
        fig.show()


class Howarth:
    '''
    Solves the Howarth flow.
    '''

    def __init__(self, x_start, x_end, nx, u_inf, nu, ymax, ny):
        self.x = np.linspace(x_start, x_end, nx)
        self.u_inf = u_inf
        self.nu = nu
        self.ymax = ymax
        self.ny = ny
        self._solve()
        self._plot_profile()
        self._plot_cf()

    def _solve(self):
        '''
        Solves the laminar boundary layer equations.
        '''
        self.ue = self.u_inf*(1-self.x)
        self.solver = Solver(self.x, self.ymax, self.ny, self.nu, self.ue)

    def _plot_profile(self):
        '''
        Plots the velocity profile.
        '''
        profiles = [
            {'y': self.solver.y, 'u': self.solver.u[-1],
                'label': 'Numerical solution', 'm': '.', 'ls': ''},
        ]
        title = ((f'Howarth flow\n'
            r'$\nu$'+f' = {self.nu:.2e} [-], '
            f'x = {self.x[-1]*1e3:.2f} [mm]'))
        plot_profiles(profiles, title)

    def _plot_cf(self):
        '''
        Plots the cf distribution along x.
        '''
        cf = 2/self.ue**2*self.nu*self.solver.du_dy
        fig, ax = plt.subplots()
        ax.plot(self.x, cf/cf[0], marker='.')
        ax.set_xlabel('x/L [-]')
        ax.set_ylabel('cf/cf0')
        fig.show()



class Hump:
    '''
    Solves the laminar boundary layer equations over the hump.
    '''

    def __init__(self, u_inf, nu, ymax, ny):
        self.u_inf = u_inf
        self.nu = nu
        self.ymax = ymax
        self.ny = ny
        self._read_geometry()
        self._calculate_ue()
        self._solve()
        self._plot_profiles()
        self._plot_y_plus()

    def _read_geometry(self):
        '''
        Reads the geometry.
        '''
        self.df = pd.read_csv('/home/cespinos/Documentos/Transdiffuse/Geometry/scanned/xz-curve.asc', skiprows=1,
            names=['x', 'y', 'z'], sep=' ')
        self.x = np.linspace(15, 155, 141)
        self.z = np.interp(self.x, self.df['x'], self.df['z'])
        dx = np.diff(self.x)
        dz = np.diff(self.z)
        ds = np.sqrt(dx**2+dz**2)
        s = np.cumsum(ds)
        s = np.concatenate(([0], s))
        s += self.x[0]
        self.s = s*1e-3

    def _calculate_ue(self):
        '''
        Calculates the external velocity.
        '''
        self.ue = self.u_inf/(1-self.z/170)
    
    def _solve(self):
        '''
        Solves the equations.
        '''
        self.solver = Solver(self.s, self.ymax, self.ny, self.nu, self.ue)
    
    def _plot_profiles(self):
        '''
        Plots the boundary layer profiles.
        '''
        step = 30
        n = int(np.round(len(self.x)/step, 0))
        indices = [step*i for i in range(n)]+[self.solver.i]
        profiles = [{} for i in range(n+1)]
        markers = get_markers_iterator()
        for i in range(len(profiles)):
            j = indices[i]
            profiles[i] = {
                'y': self.solver.y, 'u': self.solver.u[j],
                'm': next(markers), 'ls': '-',
                'label': f'x = {self.x[j]:.2f} [mm]',
            }
        title = f'Hump u = {self.u_inf:.2f} [m/s]'
        plot_profiles(profiles, title)

    def _plot_y_plus(self):
        '''
        Plots the required cell size for y+ = 1.
        '''
        fig, ax = plt.subplots()
        ax.plot(self.x, self.solver.cell_size*1e3, marker='.')
        ax.set_xlabel('x [mm]')
        ax.set_ylabel(r'$\Delta y$ [mm]')
        fig.show()


if __name__ == '__main__':
    u_inf = 12
    nu = 1.6e-5
    ymax = 10e-3
    ny = 201
    # flat_plate = FlatPlate(10e-3, 200e-3, 191, u_inf, nu, ymax, ny)
    # falkner_skan = FalknerSkan(10e-3, 200e-3, 191, u_inf, -0.15, nu, ymax, ny)
    # howarth = Howarth(1e-3, 100e-3, 100, u_inf, nu, ymax, ny)
    hump = Hump(u_inf, nu, ymax, ny)

