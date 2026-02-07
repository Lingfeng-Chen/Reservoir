import numpy as np

# 線形回帰
class LinearRegression:
    def __init__(self, N_x, N_y):
        self.N_x = N_x
        self.N_y = N_y

    def Moore_Penrose(self, A):
        return np.dot(A, np.linalg.inv(np.dot(A.T, A)))

    def get_Wout_opt(self, T, d_array, x_array):
        self.X = x_array
        self.D = d_array
        if self.N_x == T and np.linalg.det(self.X) != 0:
            return np.dot(self.D.T, np.linalg.inv(self.X))
        
        elif np.linalg.det(np.dot(self.X, self.X.T)) != 0:
            return np.dot(self.D.T, self.Moore_Penrose(self.X))
        
        else:
            return np.dot(self.D.T, np.dot(self.X, self.Moore_Penrose(np.dot(self.X.T, self.X))))

# リッジ回帰
class RigeRegression:
    def __init__(self, N_x, N_y, beta):
        self.N_x = N_x
        self.N_y = N_y
        self.beta = beta

    def get_Wout_opt(self, T, d_array, x_array):
        self.X = x_array
        self.D = d_array
        return np.dot(self.D.T, np.dot(self.X, np.linalg.inv(np.dot(self.X.T, self.X) + self.beta * np.eye(self.N_x))))

# 最小平均二乗法
class LMS:
    def __init__(self, N_x, N_y, eta, update_num):
        self.N_x = N_x
        self.N_y = N_y
        self.eta = eta
        self.update_num = update_num
        self.W_out = np.zeros([self.N_y, self.N_x])
    
    def update(self, d, x, y):
        for i in np.arange(self.update_num):
            self.W_out = self.W_out + self.eta * np.dot(d-y, x)
        return self.W_out


# 逐次最小二乗法
class RLS:
    def __init__(self, N_x, N_y, delta, lam, update_num):
        self.N_x = N_x
        self.N_y = N_y
        self.delta = delta
        self.lam = lam 
        self.update_num = update_num
        self.P = (1.0/self.delta)*np.eye(N_x, N_x)
        self.W_out = np.zeros([self.N_y, self.N_x])

    def update(self, d, x):
        x = np.reshape(x, (-1, 1))
        for i in np.arange(self.update_num):
            v = d - np.dot(self.W_out, x)
            g = (1 / self.lam * np.dot(self.P, x)) / (1 + 1 / self.lam * np.dot(x.T, np.dot(self.P, x)))
            self.P = 1 / self.lam * (self.P - np.dot(g, np.dot(x.T, self.P)))
            self.W_out = self.W_out + np.dot(v, g.T)
        return self.W_out