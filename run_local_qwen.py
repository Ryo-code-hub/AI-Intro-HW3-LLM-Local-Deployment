from modelscope import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

# 指定模型名称
model_id = "qwen/Qwen-7B-Chat"

# 自动下载模型到本地缓存
print("正在检查并加载 Qwen-7B-Chat 模型文件，第一次运行可能需要一些时间下载，请耐心等待...")
model_dir = snapshot_download(model_id)

# 加载 Tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)

# 加载模型
model = AutoModelForCausalLM.from_pretrained(
    model_dir,
    device_map="auto",
    trust_remote_code=True
).eval()

# 准备测试问题
prompt = "请说出以下两句话区别在哪里？ 1、冬天：能穿多少穿多少 2、夏天：能穿多少穿多少"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
streamer = TextStreamer(tokenizer)

# 执行推理
print("\n--- Qwen-7B-Chat 回答开始 ---")
outputs = model.generate(inputs.input_ids, streamer=streamer, max_new_tokens=300)
print("\n--- Qwen-7B-Chat 回答结束 ---")