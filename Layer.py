import numpy as np
import networkx as nx

### レイヤー設定と結合重み ###
#入力層
class Input:
    # W_inの初期化 
    def __init__(self, N_u, N_x, input_scale, distribution_type=0, seed=0):
        self.seed = seed
        np.random.seed(seed=self.seed)
        # [-input_scale,input_scale]の一様分布に従う乱数
        if distribution_type==0:
            self.W_in = np.random.uniform(-input_scale, input_scale, size=(N_x, N_u))
        # 平均0,標準偏差input_scaleである正規分布に従う乱数
        elif distribution_type==1:
            self.W_in = np.random.normal(0, input_scale, size=(N_x, N_u))

    def __call__(self, u):
        return np.dot(self.W_in, u)

#リザバー層
class Reservoir:
    # W,x,活性化関数,遅延係数αの初期化
    # Graph_type=0 -> 密度densityでノード間がランダムに結合されたグラフ
    # Graph_type=1 -> 鎖状のグラフ
    # Graph_type=2 -> 環状のグラフ
    def __init__(self, N_x, density, rho, activation_func, leaking_rate, Graph_type=0, distribution_type=0, seed=0):
        self.seed = seed
        self.W = self.make_connection(N_x, density, rho, Graph_type, distribution_type)
        self.x = np.zeros(N_x)  # リザバー状態ベクトルの初期化
        self.activation_func = activation_func
        self.alpha = leaking_rate

    def make_connection(self, N_x, density, rho, Graph_type, distribution_type):
        if Graph_type==0:
            # Erdos-Renyiランダムグラフ
            m = int(N_x*(N_x-1)*density/2)  # 総結合数
            G = nx.gnm_random_graph(N_x, m, self.seed)

        elif Graph_type==1:    
            # 鎖状グラフ
            edge_list = np.zeros((N_x, N_x))
            for i in range(0,N_x):
                if i==0:
                    edge_list[0][1]=1
                elif i==N_x-1:
                    edge_list[N_x-1][N_x-2]=1
                else:
                    edge_list[i][i-1]=1
                    edge_list[i][i+1]=1
            G = nx.Graph(edge_list)

        else:
            # 環状グラフ
            edge_list = np.zeros((N_x, N_x))
            for i in range(0,N_x):
                if i==0:
                    edge_list[0][1]=1
                    edge_list[0][N_x-1]=1
                elif i==N_x-1:
                    edge_list[N_x-1][0]=1
                    edge_list[N_x-1][N_x-2]=1
                else:
                    edge_list[i][i-1]=1
                    edge_list[i][i+1]=1
            G = nx.Graph(edge_list)
    
        # 行列への変換(結合構造のみ）
        connection = nx.to_numpy_matrix(G)
        W = np.array(connection)

        # 非ゼロ要素を一様分布に従う乱数として生成
        rec_scale = 1.0
        np.random.seed(seed=self.seed)
        # 一様分布
        if distribution_type==0:
            W *= np.random.uniform(-rec_scale, rec_scale, size=(N_x, N_x))
        # 正規分布    
        elif distribution_type==1:
            W *= np.random.normal(0, rec_scale, size=(N_x, N_x))   
        # 二値分布
        else:
            W *= np.random.choice([-1,1], size=(N_x, N_x))   

        # スペクトル半径の計算
        eigv_list = np.linalg.eig(W)[0]
        sp_radius = np.max(np.abs(eigv_list))

        # 指定のスペクトル半径rhoに合わせてスケーリング
        W *= rho / sp_radius

        return W
    
    def __call__(self, x_in):
        self.x = (1.0 - self.alpha) * self.x \
                 + self.alpha * self.activation_func(np.dot(self.W, self.x) \
                 + x_in)
        return self.x
#出力層
class Output:
    def __init__(self, N_x, N_y, seed=0):
        # 正規分布に従う乱数
        self.seed = seed
        np.random.seed(seed=self.seed)
        self.W_out = np.random.normal(size=(N_y, N_x))

    def __call__(self, x):
        return np.dot(self.W_out, x)
    
    # 学習済みの出力結合重み行列を設定
    def setweight(self, W_out_opt):
        self.W_out = W_out_opt
    
#フィードバック結合
class Feedback:
    def __init__(self, N_y, N_x, feedback_scale, seed):
        # 一様分布に従う乱数
        self.seed = seed
        np.random.seed(seed=seed)
        self.W_fb = np.random.uniform(-feedback_scale, feedback_scale, size=(N_y, N_x))

    def __call__(self, x_out):
        return np.dot(self.W_fb.T, x_out)
    