from zhipuai import ZhipuAI
from config import ZHIPU_API_KEY
import json

class LLMAnalyzer:
    def __init__(self, api_key=None):
        self.api_key = api_key  
        self.client = ZhipuAI(api_key=self.api_key)
    
    def get_role_based_advice(self, role, metrics, error_details, dataset_info, advice_type):
        role_prompts = {
            'rider': {
                'system': '你是一位亲切的配送行业专家，专门为骑手提供实用的配送建议。说话要口语化、接地气，像朋友聊天一样，给出具体可操作的建议。',
                'user': f"""
你好骑手朋友！我来给你分析一下当前的配送时长预测模型：

【当前预测表现】
- BiLSTM模型：平均误差约{metrics['BiLSTM']['MAE']}分钟，准确率约{metrics['BiLSTM']['R2']*100:.0f}%
- TCN模型：平均误差约{metrics['TCN']['MAE']}分钟，准确率约{metrics['TCN']['R2']*100:.0f}%

【目前遇到的问题】
{error_details if error_details else '暂时没有反馈的问题'}

请你用聊天的语气，从骑手的角度给出3-5条具体建议：

1. 配送时间选择方面：什么时候接单最划算？哪些时段容易超时？
2. 路线规划方面：根据预测模型，怎么选路线更高效？
3. 接单策略方面：哪些订单更容易准时送达？哪些订单需要谨慎接单？
4. 天气应对方面：恶劣天气怎么调整配送策略？
5. 沟通技巧方面：怎么和商家、客户沟通能减少超时？

每个建议请给出2-3种具体选择，让我可以根据自己情况选择。
"""
            },
            'merchant': {
                'system': '你是一位资深的餐饮运营专家，专门为商家提供运营优化建议。说话要专业但不晦涩，给出具体可落地的运营策略。',
                'user': f"""
您好商家老板！基于配送时长预测模型，为您提供运营优化建议：

【当前预测表现】
- BiLSTM模型：平均误差约{metrics['BiLSTM']['MAE']}分钟，准确率约{metrics['BiLSTM']['R2']*100:.0f}%
- TCN模型：平均误差约{metrics['TCN']['MAE']}分钟，准确率约{metrics['TCN']['R2']*100:.0f}%

【目前遇到的问题】
{error_details if error_details else '暂时没有反馈的问题'}

请从商家运营角度给出3-5条具体建议：

1. 出餐效率优化：怎么根据预测模型调整出餐节奏？
2. 订单调度策略：高峰时段怎么安排人手和资源？
3. 备货策略：根据预测怎么优化备货量？
4. 配送合作：怎么和骑手团队更好地配合？
5. 用户体验：怎么利用预测信息提升用户满意度？

每个建议请给出2-3种具体方案，方便根据实际情况选择。
"""
            },
            'other': {
                'system': '你是一位全面的数据科学和业务分析专家，为平台运营和其他用户提供专业建议。说话要清晰有条理，兼顾技术和业务视角。',
                'user': f"""
您好！基于配送时长预测模型的分析，为您提供综合建议：

【当前预测表现】
- BiLSTM模型：平均误差约{metrics['BiLSTM']['MAE']}分钟，准确率约{metrics['BiLSTM']['R2']*100:.0f}%
- TCN模型：平均误差约{metrics['TCN']['MAE']}分钟，准确率约{metrics['TCN']['R2']*100:.0f}%

【目前遇到的问题】
{error_details if error_details else '暂时没有反馈的问题'}

【数据集信息】
{dataset_info}

请根据建议类型「{advice_type}」，提供以下方面的建议：

如果是「模型优化建议」：
1. 模型结构改进方案（2-3种选择）
2. 特征工程优化方向
3. 训练策略调整建议

如果是「参赛创新建议」：
1. 业务价值阐述方式
2. 消融实验设计方案（2-3种）
3. 创新点挖掘方向

如果是「落地改进建议」：
1. 系统优化方案（2-3种选择）
2. 运维监控策略
3. 用户体验提升建议

如果是「综合分析建议」：
请综合以上所有方面给出完整分析。

请用清晰的标题和列表形式输出，每个建议给出多种选择。
"""
            }
        }
        
        if role not in role_prompts:
            role = 'other'
        
        try:
            response = self.client.chat.completions.create(
                model="glm-4",
                messages=[
                    {"role": "system", "content": role_prompts[role]['system']},
                    {"role": "user", "content": role_prompts[role]['user']}
                ],
                temperature=0.7
            )
            
            return response.choices[0].message.content
        except Exception as e:
            return f"调用大模型失败: {str(e)}\n\n建议：请检查API Key是否正确配置，或稍后重试。"
    
    def get_model_optimization_suggestions(self, metrics, error_details, dataset_info):
        prompt = f"""
你是一位深度学习专家，擅长时序预测和外卖业务分析。请根据以下信息提供专业的模型优化建议：

【数据集信息】
{dataset_info}

【当前模型评估指标】
{json.dumps(metrics, indent=2, ensure_ascii=False)}

【预测误差详情】
{error_details}

请从以下三个维度提供详细建议：

1. 模型结构优化：
   - LSTM模型的隐藏层设置、层数调整建议
   - TCN模型的通道数、膨胀卷积层数调整建议
   - 是否需要引入注意力机制或其他改进

2. 特征工程优化：
   - 哪些特征可能被遗漏
   - 特征组合和变换建议
   - 时序特征的处理方式

3. 训练策略优化：
   - 学习率调整建议
   - 损失函数选择（如加权损失处理高峰时段）
   - 正则化和防止过拟合的方法

请提供具体、可操作的建议，不要过于笼统。
"""
        
        try:
            response = self.client.chat.completions.create(
                model="glm-4",
                messages=[
                    {"role": "system", "content": "你是一位专业的深度学习工程师和数据分析专家，擅长时序预测、深度学习模型优化和业务数据分析。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7
            )
            
            return response.choices[0].message.content
        except Exception as e:
            return f"调用大模型失败: {str(e)}\n\n建议：请检查API Key是否正确配置，或稍后重试。"
    
    def get_competition_suggestions(self, project_info):
        prompt = f"""
你是一位数据科学竞赛经验丰富的专家。请根据以下项目信息，提供竞赛包装和优化建议：

【项目信息】
{project_info}

请提供以下方面的建议：

1. 业务痛点阐述：
   - 如何更好地描述外卖订单预测的实际业务价值
   - 目标用户和应用场景的精准定位

2. 消融实验设计：
   - 哪些组件可以作为消融实验的变量
   - 如何设计对比实验来证明模型的有效性

3. 创新点挖掘：
   - 当前方案的创新之处
   - 可以增加哪些创新点来提升竞赛竞争力

4. 可视化展示建议：
   - 如何设计更有说服力的图表和演示

请提供详细、专业的竞赛策略建议。
"""
        
        try:
            response = self.client.chat.completions.create(
                model="glm-4",
                messages=[
                    {"role": "system", "content": "你是一位数据科学竞赛专家，擅长项目包装、创新点挖掘和竞赛策略制定。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7
            )
            
            return response.choices[0].message.content
        except Exception as e:
            return f"调用大模型失败: {str(e)}\n\n建议：请检查API Key是否正确配置，或稍后重试。"
    
    def get_deployment_suggestions(self, model_info, performance_data):
        prompt = f"""
你是一位机器学习工程专家，擅长模型部署和性能优化。请根据以下信息提供落地优化建议：

【模型信息】
{model_info}

【性能数据】
{performance_data}

请提供以下方面的建议：

1. 模型轻量化：
   - 模型压缩和量化方法
   - 推理速度优化策略

2. 批量预测优化：
   - 如何提升批量预测的效率
   - 缓存和预计算策略

3. 在线部署方案：
   - API服务设计
   - 负载均衡和高可用方案

4. 持续改进机制：
   - 模型监控和告警
   - 定期重新训练策略

请提供具体、可实施的落地建议。
"""
        
        try:
            response = self.client.chat.completions.create(
                model="glm-4",
                messages=[
                    {"role": "system", "content": "你是一位机器学习工程专家，擅长模型部署、性能优化和系统架构设计。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7
            )
            
            return response.choices[0].message.content
        except Exception as e:
            return f"调用大模型失败: {str(e)}\n\n建议：请检查API Key是否正确配置，或稍后重试。"
    
    def get_comprehensive_analysis(self, metrics, error_details, dataset_info, project_info):
        prompt = f"""
你是一位全面的数据科学专家。请对以下外卖订单预测项目进行综合分析：

【数据集信息】
{dataset_info}

【模型评估指标】
{json.dumps(metrics, indent=2, ensure_ascii=False)}

【预测误差详情】
{error_details}

【项目信息】
{project_info}

请提供一份完整的分析报告，包括：

1. 当前模型表现评估
2. 主要问题和改进方向
3. 具体优化建议
4. 竞赛创新点建议
5. 落地实施方案

请用清晰的结构和专业的语言输出。
"""
        
        try:
            response = self.client.chat.completions.create(
                model="glm-4",
                messages=[
                    {"role": "system", "content": "你是一位资深的数据科学专家，精通深度学习、数据分析和机器学习工程。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7
            )
            
            return response.choices[0].message.content
        except Exception as e:
            return f"调用大模型失败: {str(e)}\n\n建议：请检查API Key是否正确配置，或稍后重试。"

if __name__ == '__main__':
    analyzer = LLMAnalyzer()
    
    sample_metrics = {
        "LSTM": {"MAE": 12.5, "MSE": 256.8, "RMSE": 16.03, "R²": 0.78},
        "TCN": {"MAE": 10.2, "MSE": 189.5, "RMSE": 13.77, "R²": 0.83}
    }
    
    sample_errors = "午高峰时段预测误差较大，雨天订单量预测偏低约15%"
    
    sample_dataset = "外卖订单数据集，包含订单时间、金额、配送距离、餐厅类型等特征，共约10000条记录"
    
    result = analyzer.get_model_optimization_suggestions(sample_metrics, sample_errors, sample_dataset)
    print(result)