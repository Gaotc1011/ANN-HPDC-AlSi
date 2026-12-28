import os
import random
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
from sklearn.preprocessing import MinMaxScaler
import warnings

warnings.filterwarnings('ignore')

# ----------------------------------------------------------------------
# 1. 模型与数据缩放类（保持与 train.py 完全一致）
# ----------------------------------------------------------------------
class Net(nn.Module):
    def __init__(self, input_dim):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)  # 输入层到第一隐藏层
        self.fc2 = nn.Linear(128, 64)   # 第一隐藏层到第二隐藏层
        self.fc3 = nn.Linear(64, 3)     # 第二隐藏层到输出层 (UTS, YS, EL)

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
        
    def transform(self, data):
        return self.scaler.fit_transform(data)  
        
    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)
    
    def save(self, path):
        torch.save(self.scaler, path)
    
    def load(self, path):
        self.scaler = torch.load(path)


# ----------------------------------------------------------------------
# 2. SHAP 核心分析函数
# ----------------------------------------------------------------------
def run_shap_analysis(
    data_dir='./baogang_dataset_train_20260721.csv',
    model_dir='./models/',
    output_dir='./shap_analysis/',
    input_features=None,
    target_features=None,
    inverse_scale_target=True
):
    """
    针对 train.py 训练好的 PyTorch 神经网络模型进行多目标 SHAP 解释性分析。
    """
    if input_features is None:
        input_features = ['W(Si)','W(Mg)','W(Cu)','W(Fe)','W(Mn)','W(Ti)','W(Sr)','W(Yb)']
    if target_features is None:
        target_features = ['UTS', 'YS', 'EL']

    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 加载数据
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"找不到数据集文件: {data_dir}")
        
    df = pd.read_csv(data_dir)
    X_df = df[input_features]
    
    # 2. 加载训练好的 PyTorch 模型与 Target Scaler
    model_path = os.path.join(model_dir, "model.pth")
    scaler_path = os.path.join(model_dir, "scaler.pkl")
    
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        raise FileNotFoundError(f"未找到已保存的模型或 scaler 文件，请确认 {model_dir} 中存在 model.pth 和 scaler.pkl")

    model = Net(input_dim=len(input_features))
    model.load(model_dir)
    model.eval()  # 切换至评估模式
    
    scaler = data_scaler()
    scaler.load(scaler_path)

    print("=" * 60)
    print(f"成功加载模型 [{model_path}] 和 Scaler [{scaler_path}]")
    print(f"样本数量: {X_df.shape[0]}, 特征维度: {X_df.shape[1]}")
    print("=" * 60)

    # 3. 针对每个目标构建预测函数 Wrapper
    def make_predict_fn(target_idx):
        def predict_fn(x_numpy):
            with torch.no_grad():
                x_tensor = torch.tensor(x_numpy, dtype=torch.float32)
                preds = model(x_tensor).numpy()
                if inverse_scale_target:
                    # 将模型输出从 [0,1] 反标准化为实际单位 (如 MPa, %)
                    preds = scaler.inverse_transform(preds)
                return preds[:, target_idx]
        return predict_fn

    # 4. 遍历每个目标变量开展 SHAP 分析
    shap_results = {}
    
    for idx, prop in enumerate(target_features):
        print(f"\n正在计算目标变量 [{prop}] 的 SHAP 值...")
        
        predict_fn = make_predict_fn(idx)
        
        # 构建 SHAP Explainer
        # explainer = shap.Explainer(predict_fn, X_df)
        explainer = shap.KernelExplainer(predict_fn, X_df)
        shap_values = explainer(X_df)
        
        # 提取数值矩阵
        vals = shap_values.values if hasattr(shap_values, 'values') else shap_values
        
        # 保存 SHAP 值与对应原始特征数值
        shap_cols = [f"shap_{col}" for col in input_features]
        df_shap = pd.DataFrame(vals, columns=shap_cols)
        df_combined = pd.concat([X_df.reset_index(drop=True), df_shap], axis=1)
        
        csv_path = os.path.join(output_dir, f"shap_values_{prop}.csv")
        df_combined.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"-> 已保存 SHAP 详细数值数据到: {csv_path}")
        
        # 计算特征重要性 (平均绝对 SHAP 值)
        importance = np.abs(vals).mean(axis=0)
        df_importance = pd.DataFrame({
            'Feature': input_features,
            'Mean_|SHAP|_Importance': importance
        }).sort_values(by='Mean_|SHAP|_Importance', ascending=False)
        
        imp_csv_path = os.path.join(output_dir, f"feature_importance_{prop}.csv")
        df_importance.to_csv(imp_csv_path, index=False, encoding='utf-8-sig')
        print(f"-> 已保存特征重要性数据到: {imp_csv_path}")

        # --- 绘图 1: SHAP Summary Beeswarm Plot (蜂群图) ---
        plt.figure(figsize=(9, 6), dpi=300)
        shap.summary_plot(
            vals, 
            X_df, 
            feature_names=input_features,
            show=False
        )
        plt.title(f'SHAP Summary Beeswarm Plot - {prop}', fontsize=14, pad=15)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"shap_summary_{prop}.png"), dpi=300, bbox_inches='tight')
        plt.close()

        # --- 绘图 2: SHAP Feature Importance Bar Plot (柱状图) ---
        plt.figure(figsize=(9, 6), dpi=300)
        shap.summary_plot(
            vals, 
            X_df, 
            feature_names=input_features,
            plot_type="bar",
            show=False
        )
        plt.title(f'SHAP Feature Importance Bar Plot - {prop}', fontsize=14, pad=15)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"shap_bar_{prop}.png"), dpi=300, bbox_inches='tight')
        plt.close()

        # --- 绘图 3: 前 3 重要特征的依赖图 (Dependence Plot) ---
        top_features = df_importance['Feature'].head(3).tolist()
        for f_name in top_features:
            f_idx = input_features.index(f_name)
            plt.figure(figsize=(8, 5.5), dpi=300)
            shap.dependence_plot(
                f_idx,
                vals,
                X_df,
                feature_names=input_features,
                show=False
            )
            plt.title(f'SHAP Dependence Plot: {prop} vs {f_name}', fontsize=12, pad=15)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f"shap_dependence_{prop}_{f_name}.png"), dpi=300, bbox_inches='tight')
            plt.close()

        shap_results[prop] = {
            'shap_values': vals,
            'importance': df_importance
        }
        print(f"✓ 目标 [{prop}] 的 SHAP 分析及可视化图表已全部生成！")

    print("\n" + "=" * 60)
    print(f"全部目标的 SHAP 分析完成！所有结果已保存至目录: {output_dir}")
    print("=" * 60)
    return shap_results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="PyTorch Model SHAP Analysis Tool")
    parser.add_argument("-d", "--data_dir", type=str, default='./baogang_dataset_train_20260721.csv', help="Dataset path")
    parser.add_argument("-m", "--model_dir", type=str, default='./models/', help="Model and Scaler directory")
    parser.add_argument("-o", "--output_dir", type=str, default='./shap_analysis/', help="Output directory")
    
    args = parser.parse_args()
    
    run_shap_analysis(
        data_dir=args.data_dir,
        model_dir=args.model_dir,
        output_dir=args.output_dir
    )