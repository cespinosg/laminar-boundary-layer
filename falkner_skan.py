import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcdefaults()
plt.rc('lines', markersize=6)
plt.rc('markers', fillstyle='none')
plt.rc('axes', grid=True)
plt.rc('legend', framealpha=0.7)
plt.rc('savefig', dpi=200, bbox='tight')
plt.rc('figure.constrained_layout', use=True)
plt.close('all')


class Solver:
    '''
    Solves the Falkner-Skan equation.
    '''

    def __init__(self, end, beta, delta=None):
        self.end = end
        self.beta = beta
        self.delta = 1e-2 if delta is None else delta
        self._init_arrays()

    def _init_arrays(self):
        '''
        Initialises the arrays where the solution will be stored.
        '''
        self.n = int(self.end/self.delta)+1
        self.eta = np.linspace(0, self.end, self.n)
        self.f = np.zeros(self.n)
        self.f1 = np.zeros(self.n)
        self.f2 = np.zeros(self.n)
        self._guess_f2_0()

    def _guess_f2_0(self):
        '''
        Guesses the initial value of f2 using the values from Table 4-2 of Frank
        M. White's book Viscous Fluid Flow (3rd edition).
        '''
        beta = [-0.19884, -0.18, 0.0, 0.3, 1.0, 2.0, 10.0]
        f2_0 = [0.0, 0.12864, 0.46960, 0.77476, 1.23259, 1.68722, 3.67523]
        self.f2[0] = np.interp(self.beta, beta, f2_0)

    def solve(self, solver_class, solver_kwargs=None):
        '''
        Solves the Falkner-Skan equation using the Crank-Nicolson method.
        '''
        solver_kwargs = {} if solver_kwargs is None else solver_kwargs
        print(('\nSolving the Falkner-Skan equation'
            f'\n  beta = {self.beta:.6f} [-]'
            f'\n  f2[0] = {self.f2[0]:.6f} [-]'
            f'\n  solver = {solver_class.__name__}\n'))
        self.solver_class = solver_class
        self.solver_kwargs = solver_kwargs
        self._calculate_first_point()
        self._calculate_second_point()
        self._calculate_third_point()
        self._bisect()
        self._print_solution()

    def _calculate_first_point(self):
        '''
        Calculates the first point when solving for f2_0.
        '''
        self.f2_0 = [self.f2[0]]
        self._integrate()
        self.top_bc = [self.f1[-1]-1]

    def _calculate_second_point(self):
        '''
        Calculates the second point when solving for f2_0.
        '''
        df20 = 1e-1
        self.f2[0] += df20
        self.f2_0.append(self.f2[0])
        self._integrate()
        self.top_bc.append(self.f1[-1]-1)
        if self.top_bc[0]*self.top_bc[1] > 0:
            self.f2[0] -= 2*df20
            self.f2_0[1] = self.f2[0]
            self._integrate()
            self.top_bc[1] = self.f1[-1]-1

    def _calculate_third_point(self):
        '''
        Calculates the third point when solving for f2_0.
        '''
        self.f2[0] = 0.5*(self.f2_0[0]+self.f2_0[1])
        self.f2_0.append(self.f2[0])
        self._integrate()
        self.top_bc.append(self.f1[-1]-1)

    def _bisect(self):
        '''
        Solves for f2_0 using the bisection method.
        '''
        while abs(self.top_bc[-1]) > 1e-6:
            i = -2
            while self.top_bc[-1]*self.top_bc[i] > 0:
                i -= 1
            self.f2[0] = 0.5*(self.f2_0[-1]+self.f2_0[i])
            self.f2_0.append(self.f2[0])
            self._integrate()
            self.top_bc.append(self.f1[-1]-1)

    def _integrate(self):
        '''
        Integrates the Falkner-Skan equation.
        '''
        for i in range(1, self.n):
            f0 = [self.f[i-1], self.f1[i-1], self.f2[i-1]]
            solver = self.solver_class(self.beta, f0, self.delta,
                **self.solver_kwargs)
            [self.f[i], self.f1[i], self.f2[i]] = solver.f
        print(f'  f2[0] = {self.f2[0]:.9f} [-], f1[-1] = {self.f1[-1]:.6f} [-]')

    def _print_solution(self):
        '''
        Prints the numerical solution.
        '''
        df = pd.DataFrame()
        eta_1 = np.linspace(0, 1, 11)
        eta_2 = np.linspace(1, 4, 16)
        eta_3 = np.linspace(4, self.end, int((self.end-4)/0.5+1))
        df['eta'] = np.concatenate((eta_1, eta_2[1:], eta_3[1:]))
        df['f'] = np.interp(df['eta'], self.eta, self.f)
        df['f1'] = np.interp(df['eta'], self.eta, self.f1)
        df['f2'] = np.interp(df['eta'], self.eta, self.f2)
        print(f'\nNumerical solution obtained with ')
        print(f'  delta = {self.delta:.4e} [-]\n')
        print(df)

    def to_csv(self, csv_file_path):
        '''
        Writes the results in a csv file.
        '''
        df = pd.DataFrame()
        for key in ['eta', 'f', 'f1', 'f2']:
            df[key] = self.__dict__[key]
        print(f'\nWriting {csv_file_path}')
        df.to_csv(csv_file_path, index=False)

    def calculate_velocities(self, x0, ue, nu):
        '''
        Calculates the velocity field for the given external velocity.
        '''
        u = ue*self.f1
        m = self.beta/(2-self.beta)
        due_dx = m*ue/x0
        deta_dx = self.eta*0.5*(1/ue*due_dx-1/x0)
        du_dx = due_dx*self.f1+ue*self.f2*deta_dx
        du_dx = 0.5*(du_dx[:-1]+du_dx[1:])
        y = self.eta*np.sqrt(2*nu/(m+1)*(x0/ue))
        dy = np.diff(y)
        v = np.concatenate(([0], np.cumsum(-du_dx*dy)))
        return u, y, v


class CrankNicolson:
    '''
    Integrates the Falkner-Skan equations using the Crank-Nicolson method.
    '''

    def __init__(self, beta, f0, h, tol=None):
        self.beta = beta
        self.f0 = f0
        self.h = h
        self.tol = 1e-6 if tol is None else tol
        self._solve()

    def _solve(self):
        '''
        Solves the Falkner-Skan equation using the Crank-Nicolson method.
        '''
        self.f = np.zeros(3)
        self._calculate_f3()
        self.f3 *= 2
        error = self.tol+1
        self.n = 0
        while error > self.tol:
            self._integrate()
            self.f3_0 = self.f3
            self._calculate_f3()
            error = abs(self.f3_0-self.f3)
            self.n += 1

    def _calculate_f3(self):
        '''
        Calculates the third derivative of the Blasius function.
        '''
        f3_1 = -self.f0[0]*self.f0[2]-self.beta*(1-self.f0[1]**2)
        f3_2 = -self.f[0]*self.f[2]-self.beta*(1-self.f[1]**2)
        self.f3 = 0.5*(f3_1+f3_2)

    def _integrate(self):
        '''
        Integrates the Blasius equation with the given third derivative.
        '''
        self.f[2] = self.f0[2]+self.f3*self.h
        self.f[1] = self.f0[1]+0.5*(self.f[2]+self.f0[2])*self.h
        self.f[0] = self.f0[0]+0.5*(self.f[1]+self.f0[1])*self.h


def falkner_skan(beta, f, f1, f2):
    '''
    Returns the RHS of the system of ODEs for solving the Falkner-Skan equation.
    '''
    return np.array([f1, f2, -f*f2-beta*(1-f1**2)])


class RungeKutta3:
    '''
    Solves the Falkner-Skan equation using a 3rd order Runge-Kutta method.
    '''

    def __init__(self, beta, f0, h):
        self.beta = beta
        self.f0 = f0
        self.h = h
        self._calculate_k1()
        self._calculate_k2()
        self._calculate_k3()
        self._calculate_f()

    def _calculate_k1(self):
        '''
        Calculates k1.
        '''
        self.k1 = falkner_skan(self.beta, self.f0[0], self.f0[1], self.f0[2])

    def _calculate_k2(self):
        '''
        Calculates k2.
        '''
        f = self.f0[0]+0.5*self.k1[0]*self.h
        f1 = self.f0[1]+0.5*self.k1[1]*self.h
        f2 = self.f0[2]+0.5*self.k1[2]*self.h
        self.k2 = falkner_skan(self.beta, f, f1, f2)

    def _calculate_k3(self):
        '''
        Calculates k3.
        '''
        f = self.f0[0]+(2*self.k2[0]-self.k1[0])*self.h
        f1 = self.f0[1]+(2*self.k2[1]-self.k1[1])*self.h
        f2 = self.f0[2]+(2*self.k2[2]-self.k1[2])*self.h
        self.k3 = falkner_skan(self.beta, f, f1, f2)

    def _calculate_f(self):
        '''
        Calculates the solution.
        '''
        self.f = self.f0+(self.k1+4*self.k2+self.k3)/6*self.h


class RungeKutta4:
    '''
    Solves the Falkner-Skan equation using a 4th order Runge-Kutta method.
    '''

    def __init__(self, beta, f0, h):
        self.beta = beta
        self.f0 = f0
        self.h = h
        self._calculate_k1()
        self._calculate_k2()
        self._calculate_k3()
        self._calculate_k4()
        self._calculate_f()

    def _calculate_k1(self):
        '''
        Calculates k1.
        '''
        self.k1 = falkner_skan(self.beta, self.f0[0], self.f0[1], self.f0[2])

    def _calculate_k2(self):
        '''
        Calculates k2.
        '''
        f = self.f0[0]+0.5*self.k1[0]*self.h
        f1 = self.f0[1]+0.5*self.k1[1]*self.h
        f2 = self.f0[2]+0.5*self.k1[2]*self.h
        self.k2 = falkner_skan(self.beta, f, f1, f2)

    def _calculate_k3(self):
        '''
        Calculates k3.
        '''
        f = self.f0[0]+0.5*self.k2[0]*self.h
        f1 = self.f0[1]+0.5*self.k2[1]*self.h
        f2 = self.f0[2]+0.5*self.k2[2]*self.h
        self.k3 = falkner_skan(self.beta, f, f1, f2)

    def _calculate_k4(self):
        '''
        Calculates k4.
        '''
        f = self.f0[0]+self.k3[0]*self.h
        f1 = self.f0[1]+self.k3[1]*self.h
        f2 = self.f0[2]+self.k3[2]*self.h
        self.k4 = falkner_skan(self.beta, f, f1, f2)

    def _calculate_f(self):
        '''
        Calculates the solution.
        '''
        self.f = self.f0+(self.k1+2*self.k2+2*self.k3+self.k4)/6*self.h


def flat_plate():
    '''
    Solves the Falkner-Skan equation with no pressure gradient, that is, the
    Blasius equation.
    '''
    u_inf = 12
    nu = 1.6e-5
    x0 = 10e-3
    solver = Solver(10, 0, delta=1e-1)
    solver.solve(RungeKutta4)
    u, y, v = solver.calculate_velocities(x0, u_inf, nu)
    vc = np.sqrt(nu*u_inf/(2*x0))*(solver.eta*solver.f1-solver.f)
    fig, ax = plt.subplots(1, 2, figsize=(8, 9), sharey=True)
    ax[0].plot(u, y*1e3, marker='.')
    ax[1].plot(v, y*1e3, marker='.', label='Continuity')
    ax[1].plot(vc, y*1e3, marker='x', label='Blasius')
    ax[1].legend()
    ax[0].set_xlabel('u [m/s]')
    ax[1].set_xlabel('v [m/s]')
    ax[0].set_ylabel('y [mm]')
    fig.suptitle(('Flat plate laminar boundary layer\n'
        f'nu = {nu:.2e} [m2/s], ue = {u_inf:.2e} [m/s], x0 = {x0:.2e} [m]'))
    fig.show()


def get_solver(beta):
    '''
    Returns the solver for the given beta.
    '''
    solver = Solver(10, beta, delta=1e-1)
    solver.solve(RungeKutta4)
    return solver


def calculate_profile(u_inf, nu, x0, beta):
    '''
    Returns the velocity profile for the given conditions.
    '''
    solver = get_solver(beta)
    u, y, v = solver.calculate_velocities(x0, u_inf, nu)
    return u, y, v


def plot_profile(beta):
    '''
    Plots the velocity profile.
    '''
    u_inf = 12
    nu = 1.6e-5
    x0 = 10e-3
    u, y, v = calculate_profile(u_inf, nu, x0, beta)
    fig, ax = plt.subplots(1, 2, figsize=(8, 9), sharey=True)
    ax[0].plot(u, y*1e3, marker='.')
    ax[1].plot(v, y*1e3, marker='.')
    ax[0].set_xlabel('u [m/s]')
    ax[1].set_xlabel('v [m/s]')
    ax[0].set_ylabel('y [mm]')
    fig.suptitle((f'Falkner-Skan solution beta = {solver.beta:.6f} [-]\n'
        f'nu = {nu:.2e} [m2/s], ue = {u_inf:.2e} [m/s], x0 = {x0:.2e} [m]'))
    fig.show()


if __name__ == '__main__':
    # end = 10
    # solver = Solver(end, 0.3, delta=1e-1)
    # solver.solve(CrankNicolson)
    # solver.solve(RungeKutta3)
    # solver.solve(RungeKutta4)
    # solver.to_csv('blasius.csv')
    flat_plate()
    beta = -0.1988
    plot_profile(beta)

