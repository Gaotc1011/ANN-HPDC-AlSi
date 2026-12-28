import random
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import os
import mesh
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go


# 设置随机种子
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)
    

class Net(nn.Module):
    def __init__(self, input_dim):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)  # 输入层到第一隐藏层
        self.fc2 = nn.Linear(128, 64)  # 第一隐藏层到第二隐藏层
        self.fc3 = nn.Linear(64, 3)   # 第二隐藏层到输出层

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        output = self.fc3(x)
        return output
    
    def save(self, path):
        torch.save(self.state_dict(), os.path.join(path, "model.pth"))
    
    def load(self, path):
        self.load_state_dict(torch.load(os.path.join(path, "model.pth")))

class data_scaler(object):
    def __init__(self):
        self.scaler = MinMaxScaler()
        # self.scaler = StandardScaler()
        
    def transform(self, data):
        return self.scaler.fit_transform(data)  
    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)
    
    def save(self, path):
        torch.save(self.scaler, path)
    
    def load(self, path):
        self.scaler = torch.load(path)
        

class trainer(object):
    def __init__(self, input_dim, data_dir, model_dir="./models/", prediction_dir="./prediction/", selection_dir='./selection/'):
        self.model = Net(input_dim = input_dim)
        self.data_dir = data_dir
        self.model_dir = model_dir
        self.prediction_dir = prediction_dir
        self.selection_dir = selection_dir
        if not os.path.exists(self.model_dir ):
            os.mkdir(self.model_dir )
        if not os.path.exists(self.prediction_dir ):
            os.mkdir(self.prediction_dir )
        if not os.path.exists(self.selection_dir ):
            os.mkdir(self.selection_dir )
        #在selection_dir创建input和output文件夹
        if not os.path.exists(os.path.join(self.selection_dir, "input")):
            os.mkdir(os.path.join(self.selection_dir, "input"))
        if not os.path.exists(os.path.join(self.selection_dir, "output")):
            os.mkdir(os.path.join(self.selection_dir, "output"))
        self.best_loss = 1
        
        self.scaler = data_scaler()

    def dateset_loader(self, test_size=0.1, random_state=1, input_features = [], target_features = []):
        # 提取输入特征和目标变量
        self.input_features = input_features
        self.target_features = target_features
        data = pd.read_csv(self.data_dir)
        X = data[self.input_features].values
        y = data[self.target_features].values
        self.y_origoinal = y    

        # 数据标准化
        y = self.scaler.transform(y)
        self.scaler.save(os.path.join(self.model_dir, "scaler.pkl"))

        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

        # 转换为Tensor
        self.X_train = torch.tensor(X_train, dtype=torch.float)
        self.X_test = torch.tensor(X_test, dtype=torch.float)
        self.y_train = torch.tensor(y_train, dtype=torch.float)
        self.y_test = torch.tensor(y_test, dtype=torch.float)
        # print(self.y_train)

    def train(self, epochs=1000, lr=0.001, weight_decay=0.0001):
        model = self.model
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        train_loss_history = []
        test_loss_history = []
        best_loss = 1
        for epoch in range(epochs):
            optimizer.zero_grad()
            outputs = model(self.X_train)
            train_loss = criterion(outputs, self.y_train)
            train_loss.backward()
            optimizer.step()
            train_loss_history.append(train_loss.item())

            with torch.no_grad():
                predictions = model(self.X_test)
                test_loss = criterion(predictions, self.y_test)
                test_loss_history.append(test_loss.item())
                if test_loss < best_loss:
                    best_loss = test_loss
                    self.model_save()
                    
                    print("Best model saved!",f"Epoch {epoch}, Best loss: {best_loss}")
                    
                if epoch % 100 == 0:
                    print(f'Epoch [{epoch + 1}/{epochs}], Train_Loss: {train_loss.item():.4f}, Test_Loss: {test_loss.item():.4f}')

        # 绘制loss曲线
        plt.figure(figsize=(8, 6))
        plt.plot(train_loss_history, label='Train Loss')
        plt.plot(test_loss_history, label='Test Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.model_dir, "loss.jpg"), dpi=500)
        plt.close()

        # save loss history as excel file
        loss_history = pd.DataFrame({'Train Loss': train_loss_history, 'Test Loss': test_loss_history})
        loss_history.to_excel(os.path.join(self.model_dir, "loss_history.xlsx"), index=False)
    
    def model_save(self):
        self.model.save(self.model_dir)
            
    def model_load(self):
        self.model.load(self.model_dir)
    
    def plot(self):
        model = self.model
        self.scaler.load(os.path.join(self.model_dir, "scaler.pkl"))
        y_train = self.scaler.inverse_transform(self.y_train)
        y_test = self.scaler.inverse_transform(self.y_test)
        y_train_pred = self.scaler.inverse_transform(model(self.X_train).detach().numpy())
        y_test_pred = self.scaler.inverse_transform(model(self.X_test).detach().numpy())

        # save y_train, y_train_pred, y_test, y_test_pred as excel file
        df_train = pd.DataFrame(y_train, columns=["True UTS", "True YS", "True EL"])
        df_train_pred = pd.DataFrame(y_train_pred, columns=["Predicted UTS", "Predicted YS", "Predicted EL"])
        df_test = pd.DataFrame(y_test, columns=["True UTS", "True YS", "True EL"])
        df_test_pred = pd.DataFrame(y_test_pred, columns=["Predicted UTS", "Predicted YS", "Predicted EL"])
        df_train_all = pd.concat([df_train, df_train_pred], axis=1)
        df_test_all = pd.concat([df_test, df_test_pred], axis=1)
        df_train_all.to_excel(os.path.join(self.model_dir, "train_result.xlsx"), index=False)
        df_test_all.to_excel(os.path.join(self.model_dir, "test_result.xlsx"), index=False)
        

        plt.figure(figsize=(18, 6))
        plt.subplot(131)
        plt.xlabel('True UTS')
        plt.ylabel('Predicted UTS')
        plt.plot([min(self.y_origoinal[:,0])-50, max(self.y_origoinal[:,0])+50], [min(self.y_origoinal[:,0])-50, max(self.y_origoinal[:,0])+50], 'k--', lw=1)
        typ1 = plt.scatter(y_train[:, 0], y_train_pred[:, 0], label='Train UTS')
        typ2 = plt.scatter(y_test[:, 0], y_test_pred[:, 0], label='Test UTS')
        plt.legend((typ1,typ2),('[Train]:($\mathregular{R^2}$=%.4f MSE=%.4f )' %(r2_score(y_train[:, 0], y_train_pred[:, 0]),mean_squared_error(y_train[:, 0], y_train_pred[:, 0])),
                                '[Test]:($\mathregular{R^2}$=%.4f MSE=%.4f )'  %(r2_score(y_test[:, 0], y_test_pred[:, 0]),mean_squared_error(y_test[:, 0], y_test_pred[:, 0]))),
                                    loc = 'lower right')

        plt.subplot(132)
        plt.xlabel('True YS')
        plt.ylabel('Predicted YS')
        plt.plot([min(self.y_origoinal[:,1])-30, max(self.y_origoinal[:,1])+30], [min(self.y_origoinal[:,1])-30, max(self.y_origoinal[:,1])+30], 'k--', lw=1)
        typ1 = plt.scatter(y_train[:, 1], y_train_pred[:, 1], label='Train YS')
        typ2 = plt.scatter(y_test[:, 1], y_test_pred[:, 1], label='Test YS')
        plt.legend((typ1,typ2),('[Train]:($\mathregular{R^2}$=%.4f MSE=%.4f )' %(r2_score(y_train[:, 1], y_train_pred[:, 1]),mean_squared_error(y_train[:, 1], y_train_pred[:, 1])),
                                '[Test]:($\mathregular{R^2}$=%.4f MSE=%.4f )'  %(r2_score(y_test[:, 1], y_test_pred[:, 1]),mean_squared_error(y_test[:, 1], y_test_pred[:, 1]))),
                                    loc = 'lower right')

        plt.subplot(133)
        plt.xlabel('True EL')
        plt.ylabel('Predicted EL')
        plt.plot([min(self.y_origoinal[:,2])-1, max(self.y_origoinal[:,2])+1], [min(self.y_origoinal[:,2])-1, max(self.y_origoinal[:,2])+1], 'k--', lw=1)
        typ1 = plt.scatter(y_train[:, 2], y_train_pred[:, 2], label='Train EL')
        typ2 = plt.scatter(y_test[:, 2], y_test_pred[:, 2], label='Test EL')
        plt.legend((typ1,typ2),('[Train]:($\mathregular{R^2}$=%.4f MSE=%.4f )' %(r2_score(y_train[:, 2], y_train_pred[:, 2]),mean_squared_error(y_train[:, 2], y_train_pred[:, 2])),
                                '[Test]:($\mathregular{R^2}$=%.4f MSE=%.4f )'  %(r2_score(y_test[:, 2], y_test_pred[:, 2]),mean_squared_error(y_test[:, 2], y_test_pred[:, 2]))),
                                    loc = 'lower right')
        plt.tight_layout()
        plt.savefig(os.path.join(self.model_dir, f"model_result.jpg"), dpi=500)
    
    def property_predict_single(self, data = [9.03,0.28,0.04,0.1,0.33,0.12,0.05,0.17]):
        self.scaler.load(os.path.join(self.model_dir, "scaler.pkl"))
        x = np.array(data).reshape(1,-1)
        y = self.scaler.inverse_transform(self.model(torch.tensor(x, dtype=torch.float)).detach().numpy())
        Q = y[0,0]+ y[0,1]*np.log10(y[0,2])
        print("UTS:",y[0,0],"YS:",y[0,1],"EL:",y[0,2],"Q_index:",Q)
        return y[0],Q

    def property_predict(self, mesh_dirt = './mesh_data.csv',random_mesh = None, prediction_num = 10000, UTS_threshold = 340, YS_threshold = 190, EL_threshold = 12):
        self.scaler.load(os.path.join(self.model_dir, "scaler.pkl"))
        if random_mesh:
            df_input = mesh.random_mesh(mesh_dirt, prediction_num, 50)
        else:
            df_input = mesh.grid_mesh(mesh_dirt, len(self.input_features))
        
        self.scaler.load(os.path.join(self.model_dir, "scaler.pkl"))
        x = df_input[self.input_features].values
        y = self.scaler.inverse_transform(self.model(torch.tensor(x, dtype=torch.float)).detach().numpy())
        Q = y[:,0]+ y[:,1]*np.log10(y[:,2])
        df_result = pd.concat([df_input,pd.DataFrame({'UTS':y[:,0],'YS':y[:,1],'EL':y[:,2],'Q_index':Q})], axis=1)
        df_result.to_csv(os.path.join(self.prediction_dir, 'prediction_result.csv'))

        plt.figure(figsize=(8,6))
        typ1 = plt.scatter(df_result['EL'], df_result['UTS'], c='lightgrey', s = 30 , marker = 's', label = "Prediction")
        typ2 = plt.scatter(self.y_origoinal[:,2], self.y_origoinal[:,0], c='b', s = 30 , marker = 's', label = "Experiment")
        plt.xlabel('EL (%)', )
        plt.ylabel('UTS (MPa)', )
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.prediction_dir, 'UTS-EL_prediction.jpg'),dpi = 500)
        # plt.show()

        plt.figure(figsize=(8,6))
        typ1 = plt.scatter(df_result['EL'], df_result['YS'], c='lightgrey', s = 30 , marker = 's', label = "Prediction")
        typ2 = plt.scatter(self.y_origoinal[:,2], self.y_origoinal[:,1], c='b', s = 30 , marker = 's', label = "Experiment")
        plt.xlabel('EL (%)', )
        plt.ylabel('YS (MPa)', )
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.prediction_dir, 'YS-EL_prediction.jpg'),dpi = 500)


        # 筛选出同时满足UTS>340且YS>190且EL>12的数据
        df_result_selected = df_result[(df_result['UTS']>UTS_threshold) & (df_result['YS']>YS_threshold) & (df_result['EL']>EL_threshold)]
        df_result_selected.to_csv(os.path.join(self.prediction_dir, 'prediction_selected.csv'), index=False)

        df_result = df_result[df_result['EL']>0.5]
        
        fig = px.parallel_coordinates(df_result,color="Q_index",
                                    dimensions = ['W(Si)','W(Mg)','W(Cu)','W(Fe)','W(Mn)','W(Ti)','W(Sr)','W(Yb)','UTS','YS','EL','Q_index'],
                                    color_continuous_scale = px.colors.diverging.Tealrose,
                                    color_continuous_midpoint= (max(df_result['Q_index'])-min(df_result['Q_index']))/2 + min(df_result['Q_index'])) #
        fig.update_layout(width=2000,height=800,font=dict(family='Arial',color = 'black',size = 28,))
        fig.write_image(os.path.join(self.prediction_dir, 'parallel_plot.jpg'), engine="kaleido",scale=1)
        fig.show()

        fig = px.parallel_coordinates(df_result_selected,color="Q_index",
                                    dimensions = ['W(Si)','W(Mg)','W(Cu)','W(Fe)','W(Mn)','W(Ti)','W(Sr)','W(Yb)','UTS','YS','EL','Q_index'],
                                    color_continuous_scale = px.colors.diverging.Tealrose,
                                    color_continuous_midpoint= (max(df_result_selected['Q_index'])-min(df_result_selected['Q_index']))/2 + min(df_result_selected['Q_index'])) #
        fig.update_layout(width=2000,height=800,font=dict(family='Arial',color = 'black',size = 26,))
        fig.write_image(os.path.join(self.prediction_dir, 'parallel_plot_selected.jpg'), engine="kaleido",scale=1)
    
        # fig.show()
        #绘制平行坐标轴并调整刻度值
        # fig = go.Figure(data=
        #         go.Parcoords(
        #             line = dict(color = df_result_selected["Q_index"],
        #                     colorscale = 'Tealrose',
        #                     showscale = True,
        #                     cmin = 620,
        #                     cmax = 570),
        #             dimensions = list([
        #                 dict(range = [min(df_result_selected['W(Mg)']),max(df_result_selected['W(Mg)'])],label = 'W(Mg)', values = df_result_selected['W(Mg)']),
        #                 dict(range = [min(df_result_selected['W(Si)']),max(df_result_selected['W(Si)'])],label = 'W(Si)', values = df_result_selected['W(Si)']),
        #                 dict(range = [min(df_result_selected['W(Mn)']),max(df_result_selected['W(Mn)'])],label = 'W(Mn)', values = df_result_selected['W(Mn)']),
        #                 dict(range = [min(df_result_selected['W(Fe)']),max(df_result_selected['W(Fe)'])],label = 'W(Fe)', values = df_result_selected['W(Fe)']),
        #                 dict(range = [min(df_result_selected['W(Cu)']),max(df_result_selected['W(Cu)'])],label = 'W(Cu)', values = df_result_selected['W(Cu)']),
        #                 dict(range = [min(df_result_selected['W(Ti)']),max(df_result_selected['W(Ti)'])],label = 'W(Ti)', values = df_result_selected['W(Ti)']),
        #                 dict(range = [0,0.002],label = 'W(Ni)', values = df_result_selected['W(Ni)']),
        #                 dict(range = [0,0.002],label = 'W(Cr)', values = df_result_selected['W(Cr)']),
        #                 dict(range = [0,0.002],label = 'W(Zn)', values = df_result_selected['W(Zn)']),
        #                 dict(range = [min(df_result_selected['W(Zr)']),max(df_result_selected['W(Zr)'])],label = 'W(Zr)', values = df_result_selected['W(Zr)']),
        #                 dict(range = [min(df_result_selected['UTS']),max(df_result_selected['UTS'])],label = 'UTS', values = df_result_selected['UTS']),
        #                 dict(range = [min(df_result_selected['YS']),max(df_result_selected['YS'])],label = 'YS', values = df_result_selected['YS']),
        #                 dict(range = [min(df_result_selected['EL']),max(df_result_selected['EL'])],label = 'EL', values = df_result_selected['EL']),
        #                 dict(range = [min(df_result_selected['Q_index']),max(df_result_selected['Q_index'])],label = 'Q_index', values = df_result_selected['Q_index']),
        #                 ])
        #         )
        #     )
        # fig.update_layout(width=2000,height=800,font=dict(family='Arial',color = 'black',size = 22,))
        # fig.write_image(os.path.join(self.prediction_dir, 'parallel_plot_selected.jpg'), engine="kaleido",scale=1)

    def alloy_select(self, data_list, direction):  
        # 读取self.selection_dir文件中input文件夹里的csv表格，表格名字未知
        file_path = os.path.join(self.selection_dir, 'input')
        
        files = os.listdir(file_path)# 列出 input 文件夹中的所有文件
        csv_files = [f for f in files if f.endswith('.csv')]# 筛选出 CSV 文件

        data = pd.read_csv(os.path.join(file_path, csv_files[0]))

        solutions = data[data_list].values
        #设置寻优方向，正为1，负为-1
        direction = direction
        # 按照direction改变矩阵
        solutions = solutions * direction
        pareto_frontier = find_pareto_frontier(solutions)
        #按照pareto_frontier提取data中对应的行数据
        df_pareto = data.iloc[pareto_frontier]
        # 保存 Pareto 前沿
        df_pareto.to_csv(os.path.join(self.selection_dir, 'output', 'pareto_frontier.csv'), index=False)
        print('pareto_frontier finished!')

        # 绘制 Pareto 前沿
        plt.figure(figsize=(8, 6))
        plt.scatter(data[data_list[0]], data[data_list[1]], c='lightgrey', s=30, marker='s', label="Prediction")
        plt.scatter(df_pareto[data_list[0]], df_pareto[data_list[1]], c='r', s=30, marker='o', label="Pareto Frontier")
        plt.xlabel('%s'% data_list[0])
        plt.ylabel('%s'% data_list[1])
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.selection_dir, 'output','pareto_%s-%s.jpg'% (data_list[0],data_list[1])), dpi=500)

        plt.figure(figsize=(8, 6))
        plt.scatter(data[data_list[0]], data[data_list[2]], c='lightgrey', s=30, marker='s', label="Prediction")
        plt.scatter(df_pareto[data_list[0]], df_pareto[data_list[2]], c='r', s=30, marker='o', label="Pareto Frontier")
        plt.xlabel('%s'% data_list[0])
        plt.ylabel('%s'% data_list[2])
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.selection_dir, 'output', 'pareto_%s-%s.jpg'% (data_list[0],data_list[2])), dpi=500)

        #绘制三维散点图
        if len(data_list) == 3:
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')
            ax.scatter(data[data_list[0]], data[data_list[1]], data[data_list[2]], c='lightgrey', s=30, marker='s', label="Prediction")
            ax.scatter(df_pareto[data_list[0]], df_pareto[data_list[1]], df_pareto[data_list[2]], c='r', s=30, marker='o', label="Pareto Frontier")
            ax.set_xlabel('%s'% data_list[0])
            ax.set_ylabel('%s'% data_list[1])
            ax.set_zlabel('%s'% data_list[2])
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(self.selection_dir, 'output', '3D-pareto_%s-%s-%s.jpg'% (data_list[0],data_list[1],data_list[2])), dpi=500)

          
def dominates(a, b):
    return all(a_i >= b_i for a_i, b_i in zip(a, b)) and any(a_i > b_i for a_i, b_i in zip(a, b))

def find_pareto_frontier(solutions):
    pareto_frontier = []
    for i, sol_i in enumerate(solutions):
        is_dominated = False
        for j, sol_j in enumerate(solutions):
            if i != j and dominates(sol_j, sol_i):
                is_dominated = True
                break
        if not is_dominated:
            pareto_frontier.append(i)
    return pareto_frontier 
       



if __name__ == "__main__":
    import argparse
    import logging

    parser = argparse.ArgumentParser(description = "Running Training Toolkits")

    parser.add_argument("-d", "--debug", action='store_true', default = False,
                        help = "Activating the debug information.")

    parser.add_argument("-t", "--train", action='store_true', default = False,
                        help = "Start training")

    # option for validation
    parser.add_argument("-v", "--validate", action='store_true', default = False,
                        help = "Start validation")
   
    parser.add_argument("-p", "--prediction", action='store_true', default = False,
                        help = "Property prediction")
    
    parser.add_argument("-s", "--selection", action='store_true', default = False,
                        help = "Alloy selection")

    # parser.add_argument("--maxiter", default = 1000, help = "Maximum number of iterations", type=int)

    # parse the arguments from standard input
    args = parser.parse_args()

    data_dir = './dataset_train_20260721.csv'#训练数据文件
    mesh_dirt = './mesh_data.csv'#元素筛选范围文件
    input_features = ['W(Si)','W(Mg)','W(Cu)','W(Fe)','W(Mn)','W(Ti)','W(Sr)','W(Yb)']
    target_features = ['UTS', 'YS', 'EL']
    UTS_threshold = 265
    YS_threshold = 135
    EL_threshold = 10
    prediction_num = 50000

    pareto_list = ['ETA-973',	'lgCSI',	'Q']
    #设置寻优方向，正为1，负为-1
    direction = [-1, -1, 1]

    if args.debug:
        logging.basicConfig(level=logging.DEBUG)

    trainer = trainer(data_dir=data_dir, input_dim=len(input_features))
    trainer.dateset_loader(input_features=input_features,  target_features= target_features,random_state=10)
    if args.train:
        for i in [10]:#range(1):
            trainer.dateset_loader(input_features=input_features,  target_features= target_features, random_state=i)
            trainer.train()
            trainer.plot(i)
        # trainer.train()
        # trainer.plot()


    if args.validate:
        trainer.model_load()
        trainer.plot()

    if args.prediction:
        trainer.model_load()
        trainer.property_predict_single(data = [9.03,0.3,0.04,0.1,0.33,0.12,0.05,0.17])
        # trainer.property_predict(mesh_dirt= mesh_dirt, random_mesh=10, prediction_num=prediction_num, UTS_threshold=UTS_threshold, YS_threshold=YS_threshold, EL_threshold=EL_threshold)
    
    if args.selection:
        trainer.alloy_select(data_list=pareto_list, direction = direction)