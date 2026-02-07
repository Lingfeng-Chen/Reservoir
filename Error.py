import numpy as np

# 入力層
class Error:
    def __init__(self, T, d, y):
        # T:時間
        # d:目標出力
        # y:予測出力

        self.T = T
        self.d = d 
        self.y = y
    
    #平方平均二乗誤差
    def RMSE(self):
        sum = 0
        for i in range(self.T):
            sum += np.linalg.norm(self.d[i]-self.y[i], ord=2) ** 2
        return np.sqrt(sum / self.T)
    
    #正規化平方平均二乗誤差
    def NRMSE(self):
        d_var = 0
        for i in range(self.T):
            d_var += self.d[i]
        d_var = d_var / self.T
        sum = 0
        for i in range(self.T):
            sum += np.linalg.norm(self.d[i]-d_var, ord=2) ** 2
        sum = sum / self.T
        return self.RMSE() / np.sqrt(sum)
    
    #平均絶対誤差
    def MAE(self):
        sum = 0 
        for i in range(self.T):
            sum += np.linalg.norm(self.d[i]-self.y[i], ord=1)
        return sum / self.T
    