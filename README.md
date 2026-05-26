# 2026-人工智能导论-第三次作业-大模型部署体验

本项目为《人工智能导论》第三次课程作业的代码仓库。主要包含在本地硬件环境下对两款大语言模型的部署与推理测试。

## 实验环境
 硬件支持：Intel i5-13600KF + NVIDIA RTX 5070 (12GB) + 32GB DDR5 6400MHz
 软件依赖：Python 3.10, PyTorch (cu128), Transformers 4.33.3

## 包含文件
 `run_local_qwen.py`：通义千问 (Qwen-7B-Chat) 的本地部署与流式推理脚本。
 `run_local_chatglm.py`：智谱清言 (ChatGLM3-6B) 的本地部署与完整阻塞式推理脚本。
 `requirements.txt`：项目运行所需的环境依赖列表。

## 运行方式
1. 克隆本仓库到本地。
2. 创建并激活 Python 3.10 虚拟环境。
3. 运行 `pip install -r requirements.txt` 安装依赖。
4. 直接运行上述 Python 脚本即可体验本地大模型推理。

PS：本项目仅支持在GPU上部署，在运行前请确保您的主机中配置了支持的GPU！