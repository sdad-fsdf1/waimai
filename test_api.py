import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

from zhipuai import ZhipuAI

api_key = 'eb0490bf51cb4eccb3126020e849bdda.Tr2XXaOQn2MPtwxQ'

try:
    client = ZhipuAI(api_key=api_key)
    print("客户端创建成功")
    
    response = client.chat.completions.create(
        model="glm-4",
        messages=[
            {"role": "user", "content": "你好"}
        ],
        temperature=0.7
    )
    print("API调用成功")
    content = response.choices[0].message.content
    print("响应长度:", len(content))
    
except Exception as e:
    print(f"错误: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()