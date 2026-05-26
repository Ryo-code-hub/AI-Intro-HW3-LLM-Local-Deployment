from modelscope import snapshot_download
from transformers import AutoTokenizer, AutoModel

# 指定智谱 ChatGLM3-6B 的 ModelScope 模型 ID
model_id = "ZhipuAI/chatglm3-6b"

# 自动下载并缓存模型权重
print("正在检查并加载 ChatGLM3-6B 模型文件，第一次运行需下载，请耐心等待...")
model_dir = snapshot_download(model_id)

# 加载 Tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)

# 加载模型到显存 
# PS: ChatGLM 通常使用 AutoModel 而不是 AutoModelForCausalLM
model = AutoModel.from_pretrained(
    model_dir,
    trust_remote_code=True,
    device_map="auto"
).eval()

# 准备测试问题
prompt = "请说出以下两句话区别在哪里？ 1、冬天：能穿多少穿多少 2、夏天：能穿多少穿多少"
print('\n')
print(prompt)

# 执行推理
print("\n--- ChatGLM3-6B 回答开始 ---")
# ChatGLM3 原生支持便捷的 chat 接口，直接返回完整文本和历史对话
response, history = model.chat(tokenizer, prompt, history=[])
print(response)
print("\n--- ChatGLM3-6B 回答结束 ---")