from re import A
import numpy as np
import pandas as pd
from itertools import product
import joblib
import os
import copy

def grid_mesh(range_file, ele_num):
    # 1. 导入需要预测的成分范围
    df = pd.read_csv(range_file)
    columns = df.columns.values[1:]

    df = df[columns]

    df_test = pd.DataFrame(data=None, columns=columns)
    n_ele = len(columns)

    # 2. 开始随机取点
    min, max = df.loc[0], df.loc[1]
    points = df.loc[3]

    # mesh points
    n = ele_num-1
    results = np.linspace(start=min[n], stop=max[n], num=int(points[n]), endpoint=True)
    repeat_num = int(points[n-1])
    if ele_num == 1:
        mesh_results = results
    else:
        # 对于维度为2的mesh
        mesh_results = [x for x in results] * repeat_num
        print("======================================[%d/%d]" % ((ele_num-1), (ele_num-1)) )
        print("[Number] = ", np.size(mesh_results, 0))

        for i in range(2, ele_num+1):
            print("======================================[%d/%d]" % ((ele_num-i), (ele_num-1)) )
            n = ele_num-i
            a = np.linspace(start=min[n], stop=max[n], num=int(points[n]), endpoint=True)
            # b = np.transpose(ele_list_one)
            if i == 2:
                # 对于维度为2的mesh
                b = a.repeat(np.size(mesh_results, 0)/len(a))
            else:
                # mesh_results 需要重复新列的num=len(新列)次
                c = copy.deepcopy(mesh_results)
                d = c
                for j in range(1, len(a)):
                    d = np.r_[d, c]
                mesh_results = d
                print(np.size(mesh_results, 0))
                b = a.repeat(np.size(mesh_results, 0)/len(a))
            
            # 纵向合并 np.vstack((a, b)) or np.r_[a, b]
            # 横向合并 np.hstack((a, b)) or np.c_[a, b]
            mesh_results = np.c_[b, mesh_results]
            print(np.size(mesh_results, 0))

        # ------------------------------------------------------------------------------
        df_mesh = pd.DataFrame(data=mesh_results, columns=columns[0:ele_num])
        return df_mesh
        # df_mesh.to_csv(output_file)

# if __name__ == "__main__":
#     range_file = "./mesh/X_Ti40_test-result.csv"
#     output_file = "./results/X_Ti40-mesh-results.csv"
#     # range_file = "./mesh/test-result.csv"
#     # output_file = "./results/0-mesh-results.csv"
#     ele_num = 6
#     mesh_points(range_file, ele_num)



def random_mesh(range_file, data_number,seed):
    # 设置随机数种子以确保结果可重复性（可选）
    np.random.seed(seed)

    # 导入需要预测的成分范围
    df = pd.read_csv(range_file)
    columns = df.columns.values[1:]
    df = df[columns]
    min_values, max_values = df.loc[0], df.loc[1]

    # 定义生成的随机数矩阵的形状（行数和列数）
    num_rows = data_number
    num_cols = len(columns)

    # 为每个维度生成随机数
    random_data = []
    for i in range(num_cols):
        random_data.append(np.round(np.random.uniform(min_values[i], max_values[i], num_rows), decimals=4))

    # 创建一个DataFrame，每列对应一个维度
    df_mesh = pd.DataFrame({a: random_data[b] for a,b in zip(columns,range(num_cols))})

    # 打印生成的DataFrame
    print("Generated DataFrame:" )
    print(df_mesh)
    return df_mesh

# if __name__ == "__main__":
#     range_file = './prediction/mesh_data.csv'
#     ele_num = 100000
#     mesh_points(range_file, ele_num)
